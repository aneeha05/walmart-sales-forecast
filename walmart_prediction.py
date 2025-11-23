"""
Future Sales Prediction Script
Predicts sales for future periods
"""

import pandas as pd
import numpy as np
import pickle
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def load_trained_artifacts():
    """
    Load trained model and preprocessing artifacts
    
    Returns:
    --------
    dict containing model, scaler, and feature names
    """
    print("Loading trained artifacts...")
    
    with open('best_model.pkl', 'rb') as f:
        model = pickle.load(f)
    
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    
    with open('feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)
    
    print("Loaded: model, scaler, feature names")
    
    return model, scaler, feature_names

def create_future_dates(start_date, periods=12):
    """
    Create future date range
    
    Parameters:
    -----------
    start_date : datetime
        Starting date for predictions
    periods : int
        Number of future periods to predict
    
    Returns:
    --------
    dates : list
        List of future dates
    """
    dates = [start_date + timedelta(weeks=i) for i in range(1, periods + 1)]
    return dates

def prepare_future_features(future_dates, last_known_data, feature_names):
    """
    Prepare features for future predictions
    
    Parameters:
    -----------
    future_dates : list
        List of future dates
    last_known_data : pandas DataFrame
        Last known historical data for lag features
    feature_names : list
        List of required feature names
    
    Returns:
    --------
    future_df : pandas DataFrame
        Dataframe with features for future predictions
    """
    print(f"\nPreparing features for {len(future_dates)} future periods...")
    
    # Create base dataframe
    future_df = pd.DataFrame({'Date': future_dates})
    
    # Extract time features
    future_df['Year'] = future_df['Date'].dt.year
    future_df['Month'] = future_df['Date'].dt.month
    future_df['Day'] = future_df['Date'].dt.day
    future_df['Week'] = future_df['Date'].dt.isocalendar().week
    future_df['DayOfWeek'] = future_df['Date'].dt.dayofweek
    future_df['DayOfYear'] = future_df['Date'].dt.dayofyear
    future_df['Quarter'] = future_df['Date'].dt.quarter
    future_df['IsWeekend'] = (future_df['DayOfWeek'] >= 5).astype(int)
    
    # Cyclical features
    future_df['Month_Sin'] = np.sin(2 * np.pi * future_df['Month'] / 12)
    future_df['Month_Cos'] = np.cos(2 * np.pi * future_df['Month'] / 12)
    future_df['Week_Sin'] = np.sin(2 * np.pi * future_df['Week'] / 52)
    future_df['Week_Cos'] = np.cos(2 * np.pi * future_df['Week'] / 52)
    
    # For lag features, use last known values
    # This is a simplified approach - for production, you'd iteratively predict
    last_sales = last_known_data['Weekly_Sales'].iloc[-12:].values
    
    # Create lag features (using last known values)
    if len(last_sales) >= 1:
        future_df['Weekly_Sales_Lag_1'] = last_sales[-1]
    if len(last_sales) >= 2:
        future_df['Weekly_Sales_Lag_2'] = last_sales[-2]
    if len(last_sales) >= 3:
        future_df['Weekly_Sales_Lag_3'] = last_sales[-3]
    if len(last_sales) >= 4:
        future_df['Weekly_Sales_Lag_4'] = last_sales[-4]
    if len(last_sales) >= 8:
        future_df['Weekly_Sales_Lag_8'] = last_sales[-8]
    if len(last_sales) >= 12:
        future_df['Weekly_Sales_Lag_12'] = last_sales[-12]
    
    # Rolling features (using last known values)
    future_df['Weekly_Sales_RollingMean_4'] = np.mean(last_sales[-4:])
    future_df['Weekly_Sales_RollingMean_8'] = np.mean(last_sales[-8:])
    future_df['Weekly_Sales_RollingMean_12'] = np.mean(last_sales[-12:])
    future_df['Weekly_Sales_RollingStd_4'] = np.std(last_sales[-4:])
    future_df['Weekly_Sales_RollingStd_8'] = np.std(last_sales[-8:])
    future_df['Weekly_Sales_RollingStd_12'] = np.std(last_sales[-12:])
    
    # Difference features
    if len(last_sales) >= 2:
        future_df['Weekly_Sales_Diff_1'] = last_sales[-1] - last_sales[-2]
    if len(last_sales) >= 5:
        future_df['Weekly_Sales_Diff_4'] = last_sales[-1] - last_sales[-5]
    
    # Add other features if they exist in feature_names
    for fname in feature_names:
        if fname not in future_df.columns and fname in last_known_data.columns:
            # Use last known value or median
            if last_known_data[fname].dtype in [np.int64, np.float64]:
                future_df[fname] = last_known_data[fname].iloc[-1]
    
    # Ensure all required features exist
    for fname in feature_names:
        if fname not in future_df.columns:
            future_df[fname] = 0
    
    # Select only required features in correct order
    future_df = future_df[feature_names]
    
    print(f"Future features shape: {future_df.shape}")
    
    return future_df

def predict_future_sales(periods=12, input_file='walmart_features.csv'):
    """
    Predict future sales
    
    Parameters:
    -----------
    periods : int
        Number of future periods to predict
    input_file : str
        Path to historical featured data
    
    Returns:
    --------
    predictions_df : pandas DataFrame
        Dataframe with future predictions
    """
    print("="*50)
    print("Future Sales Prediction")
    print("="*50)
    
    # Load trained artifacts
    model, scaler, feature_names = load_trained_artifacts()
    
    # Load historical data
    print(f"\nLoading historical data from {input_file}...")
    df = pd.read_csv(input_file)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')
    
    print(f"Historical data shape: {df.shape}")
    print(f"Last known date: {df['Date'].max()}")
    
    # Create future dates
    last_date = df['Date'].max()
    future_dates = create_future_dates(last_date, periods)
    
    print(f"\nPredicting for dates: {future_dates[0]} to {future_dates[-1]}")
    
    # Prepare future features
    future_features = prepare_future_features(future_dates, df, feature_names)
    
    # Scale features
    future_features_scaled = scaler.transform(future_features)
    
    # Make predictions
    print("\nMaking predictions...")
    predictions = model.predict(future_features_scaled)
    
    # Create results dataframe
    predictions_df = pd.DataFrame({
        'Date': future_dates,
        'Predicted_Sales': predictions
    })
    
    # Add time features for context
    predictions_df['Year'] = predictions_df['Date'].dt.year
    predictions_df['Month'] = predictions_df['Date'].dt.month
    predictions_df['Week'] = predictions_df['Date'].dt.isocalendar().week
    predictions_df['Month_Name'] = predictions_df['Date'].dt.month_name()
    
    # Save predictions
    output_file = 'future_predictions.csv'
    predictions_df.to_csv(output_file, index=False)
    print(f"\nPredictions saved to: {output_file}")
    
    # Display predictions
    print("\n" + "="*50)
    print("Future Sales Predictions")
    print("="*50)
    print(predictions_df.to_string(index=False))
    
    # Summary statistics
    print("\n" + "="*50)
    print("Prediction Statistics")
    print("="*50)
    print(f"Average Predicted Sales: ${predictions.mean():,.2f}")
    print(f"Min Predicted Sales: ${predictions.min():,.2f}")
    print(f"Max Predicted Sales: ${predictions.max():,.2f}")
    print(f"Std Deviation: ${predictions.std():,.2f}")
    
    return predictions_df

if __name__ == "__main__":
    # Predict next 12 weeks
    predictions = predict_future_sales(periods=12)
    
    print("\n" + "="*50)
    print("Future Prediction Complete!")
    print("="*50)

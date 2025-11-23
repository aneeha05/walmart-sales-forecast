"""
Walmart Sales Data Preprocessing Script
This script loads and preprocesses the Walmart sales data
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_data(filepath='Walmart_Sales.csv'):
    """
    Load and preprocess Walmart sales data
    
    Parameters:
    -----------
    filepath : str
        Path to the CSV file
    
    Returns:
    --------
    df : pandas DataFrame
        Preprocessed data
    """
    print("Loading data...")
    df = pd.read_csv(filepath)
    
    print(f"Initial data shape: {df.shape}")
    print(f"\nColumns: {df.columns.tolist()}")
    print(f"\nFirst few rows:")
    print(df.head())
    
    # Display basic info
    print("\n" + "="*50)
    print("Data Info:")
    print("="*50)
    df.info()
    
    print("\n" + "="*50)
    print("Missing Values:")
    print("="*50)
    print(df.isnull().sum())
    
    print("\n" + "="*50)
    print("Statistical Summary:")
    print("="*50)
    print(df.describe())
    
    # Convert Date column to datetime
    print("\nConverting Date column to datetime...")
    df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y', errors='coerce')
    
    # Sort by date
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Handle missing values
    print("\nHandling missing values...")
    
    # For numeric columns, fill with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
            print(f"Filled {col} missing values with median")
    
    print(f"\nFinal data shape: {df.shape}")
    print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
    
    # Save preprocessed data
    output_file = 'walmart_preprocessed.csv'
    df.to_csv(output_file, index=False)
    print(f"\nPreprocessed data saved to: {output_file}")
    
    return df

if __name__ == "__main__":
    # Load and preprocess data
    df = load_and_preprocess_data('Walmart_Sales.csv')
    
    print("\n" + "="*50)
    print("Preprocessing Complete!")
    print("="*50)

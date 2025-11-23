"""
Model Training Script for Walmart Sales Prediction
Trains multiple regression models and evaluates performance
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

def prepare_data(df, target_col='Weekly_Sales', test_size=0.2, random_state=42):
    """
    Prepare data for model training
    
    Parameters:
    -----------
    df : pandas DataFrame
        Input dataframe with features
    target_col : str
        Target column name
    test_size : float
        Proportion of test set
    random_state : int
        Random state for reproducibility
    
    Returns:
    --------
    X_train, X_test, y_train, y_test : arrays
        Train and test splits
    feature_names : list
        List of feature names
    scaler : StandardScaler
        Fitted scaler object
    """
    print("Preparing data for modeling...")
    
    # Select features (exclude non-numeric and target columns)
    exclude_cols = [target_col, 'Date', 'MonthName']
    if 'Store' in df.columns:
        exclude_cols.append('Store')
    if 'Dept' in df.columns:
        exclude_cols.append('Dept')
    
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    # Ensure all features are numeric
    X = df[feature_cols].select_dtypes(include=[np.number])
    y = df[target_col]
    
    print(f"Features: {len(X.columns)}")
    print(f"Samples: {len(X)}")
    
    # Split data (time-based split for time series)
    # Sort by date to maintain temporal order
    if 'Date' in df.columns:
        df_sorted = df.sort_values('Date')
        X = df_sorted[X.columns]
        y = df_sorted[target_col]
        
        # Use last test_size proportion as test set
        split_idx = int(len(X) * (1 - test_size))
        X_train = X.iloc[:split_idx]
        X_test = X.iloc[split_idx:]
        y_train = y.iloc[:split_idx]
        y_test = y.iloc[split_idx:]
        print(f"\nUsing time-based split: train {len(X_train)}, test {len(X_test)}")
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        print(f"\nUsing random split: train {len(X_train)}, test {len(X_test)}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns.tolist(), scaler

def evaluate_model(y_true, y_pred, model_name):
    """
    Evaluate model performance
    
    Parameters:
    -----------
    y_true : array
        True values
    y_pred : array
        Predicted values
    model_name : str
        Name of the model
    
    Returns:
    --------
    metrics : dict
        Dictionary of evaluation metrics
    """
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    metrics = {
        'Model': model_name,
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'R2_Score': r2,
        'MAPE': mape
    }
    
    return metrics

def train_models(X_train, X_test, y_train, y_test):
    """
    Train multiple regression models
    
    Parameters:
    -----------
    X_train, X_test, y_train, y_test : arrays
        Train and test data
    
    Returns:
    --------
    results : pandas DataFrame
        Evaluation results for all models
    trained_models : dict
        Dictionary of trained models
    """
    print("\n" + "="*50)
    print("Training Models")
    print("="*50)
    
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Lasso Regression': Lasso(alpha=1.0),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    results = []
    trained_models = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Evaluate on training set
        train_metrics = evaluate_model(y_train, y_train_pred, f"{name} (Train)")
        
        # Evaluate on test set
        test_metrics = evaluate_model(y_test, y_test_pred, f"{name} (Test)")
        
        results.append(train_metrics)
        results.append(test_metrics)
        
        # Store trained model
        trained_models[name] = {
            'model': model,
            'train_pred': y_train_pred,
            'test_pred': y_test_pred
        }
        
        print(f"  Train R² Score: {train_metrics['R2_Score']:.4f}")
        print(f"  Test R² Score: {test_metrics['R2_Score']:.4f}")
        print(f"  Test RMSE: {test_metrics['RMSE']:.2f}")
        print(f"  Test MAPE: {test_metrics['MAPE']:.2f}%")
    
    results_df = pd.DataFrame(results)
    
    return results_df, trained_models

def save_models_and_results(trained_models, results_df, feature_names, scaler):
    """
    Save trained models and results
    
    Parameters:
    -----------
    trained_models : dict
        Dictionary of trained models
    results_df : pandas DataFrame
        Evaluation results
    feature_names : list
        List of feature names
    scaler : StandardScaler
        Fitted scaler
    """
    print("\n" + "="*50)
    print("Saving Models and Results")
    print("="*50)
    
    # Save best model (highest test R2 score)
    test_results = results_df[results_df['Model'].str.contains('Test')]
    best_model_name = test_results.loc[test_results['R2_Score'].idxmax(), 'Model'].replace(' (Test)', '')
    best_model = trained_models[best_model_name]['model']
    
    print(f"\nBest Model: {best_model_name}")
    
    # Save best model
    with open('best_model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    print("Saved: best_model.pkl")
    
    # Save all models
    with open('all_models.pkl', 'wb') as f:
        pickle.dump(trained_models, f)
    print("Saved: all_models.pkl")
    
    # Save scaler
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("Saved: scaler.pkl")
    
    # Save feature names
    with open('feature_names.pkl', 'wb') as f:
        pickle.dump(feature_names, f)
    print("Saved: feature_names.pkl")
    
    # Save results
    results_df.to_csv('model_results.csv', index=False)
    print("Saved: model_results.csv")
    
    return best_model_name

def main(input_file='walmart_features.csv'):
    """
    Main training pipeline
    
    Parameters:
    -----------
    input_file : str
        Path to featured data CSV
    """
    print("="*50)
    print("Walmart Sales Prediction - Model Training")
    print("="*50)
    
    # Load featured data
    print(f"\nLoading data from {input_file}...")
    df = pd.read_csv(input_file)
    print(f"Data shape: {df.shape}")
    
    # Prepare data
    X_train, X_test, y_train, y_test, feature_names, scaler = prepare_data(df)
    
    # Train models
    results_df, trained_models = train_models(X_train, X_test, y_train, y_test)
    
    # Display results
    print("\n" + "="*50)
    print("Model Performance Summary")
    print("="*50)
    print(results_df.to_string(index=False))
    
    # Save models and results
    best_model_name = save_models_and_results(trained_models, results_df, feature_names, scaler)
    
    print("\n" + "="*50)
    print("Training Complete!")
    print(f"Best Model: {best_model_name}")
    print("="*50)
    
    return results_df, trained_models

if __name__ == "__main__":
    results, models = main()

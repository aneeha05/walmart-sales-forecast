"""
Visualization Script for Walmart Sales Prediction
Plots actual vs predicted values and other insights
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def load_models_and_data():
    """
    Load trained models and data
    
    Returns:
    --------
    dict containing models, data, and predictions
    """
    print("Loading models and data...")
    
    # Load models
    with open('all_models.pkl', 'rb') as f:
        trained_models = pickle.load(f)
    
    # Load feature data
    df = pd.read_csv('walmart_features.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Load results
    results_df = pd.read_csv('model_results.csv')
    
    print(f"Loaded {len(trained_models)} models")
    print(f"Data shape: {df.shape}")
    
    return trained_models, df, results_df

def plot_actual_vs_predicted(y_true, y_pred, model_name, dataset_type='Test'):
    """
    Plot actual vs predicted values
    
    Parameters:
    -----------
    y_true : array
        True values
    y_pred : array
        Predicted values
    model_name : str
        Name of the model
    dataset_type : str
        'Train' or 'Test'
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Scatter plot
    axes[0].scatter(y_true, y_pred, alpha=0.5, s=20)
    axes[0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 
                 'r--', lw=2, label='Perfect Prediction')
    axes[0].set_xlabel('Actual Sales', fontsize=12)
    axes[0].set_ylabel('Predicted Sales', fontsize=12)
    axes[0].set_title(f'{model_name} - Actual vs Predicted ({dataset_type})', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Residual plot
    residuals = y_true - y_pred
    axes[1].scatter(y_pred, residuals, alpha=0.5, s=20)
    axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[1].set_xlabel('Predicted Sales', fontsize=12)
    axes[1].set_ylabel('Residuals', fontsize=12)
    axes[1].set_title(f'{model_name} - Residual Plot ({dataset_type})', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'actual_vs_predicted_{model_name.replace(" ", "_")}_{dataset_type}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Saved: actual_vs_predicted_{model_name.replace(' ', '_')}_{dataset_type}.png")

def plot_time_series_predictions(df, y_true, y_pred, model_name, test_size=0.2):
    """
    Plot time series of actual vs predicted values
    
    Parameters:
    -----------
    df : pandas DataFrame
        Original dataframe with Date column
    y_true : array
        True values
    y_pred : array
        Predicted values
    model_name : str
        Name of the model
    test_size : float
        Proportion of test set
    """
    fig, ax = plt.subplots(figsize=(16, 6))
    
    # Create date index
    df_sorted = df.sort_values('Date')
    dates = df_sorted['Date'].values
    
    # Split into train and test based on test_size
    split_idx = int(len(dates) * (1 - test_size))
    
    # Plot actual values
    ax.plot(dates, df_sorted['Weekly_Sales'].values, label='Actual Sales', 
            color='blue', linewidth=2, alpha=0.7)
    
    # Plot predicted values (test set only)
    ax.plot(dates[split_idx:], y_pred, label=f'{model_name} Predictions', 
            color='red', linewidth=2, alpha=0.7)
    
    # Add vertical line to separate train/test
    ax.axvline(x=dates[split_idx], color='green', linestyle='--', 
               linewidth=2, label='Train/Test Split', alpha=0.7)
    
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Weekly Sales', fontsize=12)
    ax.set_title(f'{model_name} - Time Series: Actual vs Predicted Sales', 
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'time_series_{model_name.replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Saved: time_series_{model_name.replace(' ', '_')}.png")

def plot_model_comparison(results_df):
    """
    Plot comparison of model performance
    
    Parameters:
    -----------
    results_df : pandas DataFrame
        Model evaluation results
    """
    # Filter test results only
    test_results = results_df[results_df['Model'].str.contains('Test')].copy()
    test_results['Model'] = test_results['Model'].str.replace(' (Test)', '')
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # R2 Score comparison
    axes[0, 0].bar(test_results['Model'], test_results['R2_Score'], color='steelblue')
    axes[0, 0].set_ylabel('R² Score', fontsize=12)
    axes[0, 0].set_title('Model Comparison - R² Score', fontsize=14, fontweight='bold')
    axes[0, 0].tick_params(axis='x', rotation=45)
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    # RMSE comparison
    axes[0, 1].bar(test_results['Model'], test_results['RMSE'], color='coral')
    axes[0, 1].set_ylabel('RMSE', fontsize=12)
    axes[0, 1].set_title('Model Comparison - RMSE (Lower is Better)', fontsize=14, fontweight='bold')
    axes[0, 1].tick_params(axis='x', rotation=45)
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # MAE comparison
    axes[1, 0].bar(test_results['Model'], test_results['MAE'], color='lightgreen')
    axes[1, 0].set_ylabel('MAE', fontsize=12)
    axes[1, 0].set_title('Model Comparison - MAE (Lower is Better)', fontsize=14, fontweight='bold')
    axes[1, 0].tick_params(axis='x', rotation=45)
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # MAPE comparison
    axes[1, 1].bar(test_results['Model'], test_results['MAPE'], color='plum')
    axes[1, 1].set_ylabel('MAPE (%)', fontsize=12)
    axes[1, 1].set_title('Model Comparison - MAPE (Lower is Better)', fontsize=14, fontweight='bold')
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Saved: model_comparison.png")

def plot_feature_importance(model, feature_names, model_name, top_n=15):
    """
    Plot feature importance for tree-based models
    
    Parameters:
    -----------
    model : trained model
        Trained model object
    feature_names : list
        List of feature names
    model_name : str
        Name of the model
    top_n : int
        Number of top features to display
    """
    if not hasattr(model, 'feature_importances_'):
        print(f"Feature importance not available for {model_name}")
        return
    
    # Get feature importances
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    
    plt.figure(figsize=(12, 8))
    plt.barh(range(top_n), importances[indices], color='teal')
    plt.yticks(range(top_n), [feature_names[i] for i in indices])
    plt.xlabel('Feature Importance', fontsize=12)
    plt.title(f'{model_name} - Top {top_n} Feature Importance', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig(f'feature_importance_{model_name.replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Saved: feature_importance_{model_name.replace(' ', '_')}.png")

def main():
    """
    Main visualization pipeline
    """
    print("="*50)
    print("Walmart Sales Prediction - Visualization")
    print("="*50)
    
    # Load models and data
    trained_models, df, results_df = load_models_and_data()
    
    # Load feature names
    with open('feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)
    
    # Prepare data for visualization
    test_size = 0.2
    split_idx = int(len(df) * (1 - test_size))
    y_test = df.sort_values('Date')['Weekly_Sales'].iloc[split_idx:].values
    
    # Plot model comparison
    print("\nCreating model comparison plot...")
    plot_model_comparison(results_df)
    
    # Find best model
    test_results = results_df[results_df['Model'].str.contains('Test')]
    best_model_name = test_results.loc[test_results['R2_Score'].idxmax(), 'Model'].replace(' (Test)', '')
    print(f"\nBest Model: {best_model_name}")
    
    # Plot for best model
    print(f"\nCreating visualizations for {best_model_name}...")
    best_model_data = trained_models[best_model_name]
    y_test_pred = best_model_data['test_pred']
    
    # Actual vs Predicted
    plot_actual_vs_predicted(y_test, y_test_pred, best_model_name, 'Test')
    
    # Time series plot
    plot_time_series_predictions(df, y_test, y_test_pred, best_model_name, test_size)
    
    # Feature importance (if applicable)
    plot_feature_importance(best_model_data['model'], feature_names, best_model_name)
    
    print("\n" + "="*50)
    print("Visualization Complete!")
    print("="*50)

if __name__ == "__main__":
    main()

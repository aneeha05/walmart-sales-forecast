# Walmart Sales Forecasting Project

A comprehensive machine learning project for predicting future Walmart sales using historical data with time-series features and multiple regression models.

## 📋 Project Overview

This project implements end-to-end sales forecasting pipeline including:
- Data preprocessing and cleaning
- Feature engineering with time-based features and lag values
- Multiple regression models (Linear, Ridge, Lasso, Random Forest, Gradient Boosting)
- Model evaluation and comparison
- Future sales prediction
- Interactive Streamlit dashboard

## 📁 Project Structure

```
walmart-sales-forecasting/
├── 1_data_preprocessing.py       # Data loading and preprocessing
├── 2_feature_engineering.py      # Create time-based and lag features
├── 3_model_training.py           # Train and evaluate models
├── 4_visualization.py            # Generate visualizations
├── 5_predict_future.py           # Predict future sales
├── streamlit_app.py              # Interactive dashboard
├── requirements.txt              # Python dependencies
└── Walmart_Sales.csv             # Your dataset (required)
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. Clone or download this project

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Place your `Walmart_Sales.csv` file in the project directory

### Running the Pipeline

**Step 1: Data Preprocessing**
```bash
python 1_data_preprocessing.py
```
This will:
- Load the Walmart sales dataset
- Handle missing values
- Convert date formats
- Generate `walmart_preprocessed.csv`

**Step 2: Feature Engineering**
```bash
python 2_feature_engineering.py
```
This will:
- Create time-based features (year, month, day, week, etc.)
- Generate lag features (1, 2, 3, 4, 8, 12 periods)
- Create rolling window statistics (mean, std)
- Add cyclical features for seasonality
- Generate `walmart_features.csv`

**Step 3: Model Training**
```bash
python 3_model_training.py
```
This will:
- Train 5 different regression models
- Evaluate performance using R², RMSE, MAE, MAPE
- Save the best model and all trained models
- Generate `model_results.csv`

**Step 4: Visualization**
```bash
python 4_visualization.py
```
This will:
- Create actual vs predicted plots
- Generate time series comparisons
- Plot model performance comparisons
- Show feature importance (for tree-based models)
- Save all plots as PNG files

**Step 5: Future Predictions**
```bash
python 5_predict_future.py
```
This will:
- Predict sales for the next 12 weeks (configurable)
- Generate `future_predictions.csv`
- Display prediction statistics

### Running the Streamlit App

```bash
streamlit run streamlit_app.py
```

The app will open in your browser with:
- Interactive dashboard with 5 tabs
- Real-time model selection
- Future predictions generator
- Data visualization tools
- Data explorer and download options

## 📊 Features Created

### Time-Based Features
- Year, Month, Day, Week, Quarter
- Day of Week, Day of Year
- Weekend indicator
- Cyclical encoding (sin/cos for month and week)

### Lag Features
- Sales lag: 1, 2, 3, 4, 8, 12 periods

### Rolling Window Features
- Rolling mean: 4, 8, 12 periods
- Rolling standard deviation: 4, 8, 12 periods

### Difference Features
- First difference (1 period)
- Fourth difference (4 periods)

## 🤖 Models Implemented

1. **Linear Regression** - Baseline model
2. **Ridge Regression** - L2 regularization
3. **Lasso Regression** - L1 regularization
4. **Random Forest** - Ensemble of decision trees
5. **Gradient Boosting** - Sequential ensemble method

## 📈 Evaluation Metrics

- **R² Score**: Coefficient of determination
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **MAPE**: Mean Absolute Percentage Error

## 📂 Output Files

After running all scripts, you'll have:

- `walmart_preprocessed.csv` - Cleaned data
- `walmart_features.csv` - Data with engineered features
- `best_model.pkl` - Best performing model
- `all_models.pkl` - All trained models
- `scaler.pkl` - Feature scaler
- `feature_names.pkl` - Feature names list
- `model_results.csv` - Model performance metrics
- `future_predictions.csv` - Future sales predictions
- Multiple PNG visualization files

## 🎯 Usage Examples

### Predict Different Number of Periods

Edit `5_predict_future.py`:
```python
predictions = predict_future_sales(periods=26)  # Predict 26 weeks
```

### Use Different Test Split

Edit `3_model_training.py`:
```python
X_train, X_test, y_train, y_test = prepare_data(df, test_size=0.3)  # 30% test
```

### Add More Models

Edit `3_model_training.py` and add to the models dictionary:
```python
from sklearn.svm import SVR
models['SVR'] = SVR(kernel='rbf')
```

## 📊 Streamlit Dashboard Features

- **Overview Tab**: Dataset statistics and sales trends
- **Performance Tab**: Model comparison and metrics
- **Predictions Tab**: Generate future sales predictions
- **Visualizations Tab**: Actual vs predicted plots
- **Data Explorer Tab**: Filter and download data

## 🔧 Troubleshooting

**Issue**: ModuleNotFoundError
- Solution: Run `pip install -r requirements.txt`

**Issue**: FileNotFoundError for Walmart_Sales.csv
- Solution: Ensure the CSV file is in the same directory

**Issue**: Out of memory error
- Solution: Reduce the dataset size or use a machine with more RAM

**Issue**: Streamlit app not loading models
- Solution: Run scripts 1-3 first to generate required .pkl files

## 📝 Dataset Requirements

The Walmart_Sales.csv should contain at minimum:
- `Date` column (date format)
- `Weekly_Sales` column (numeric)
- Additional columns like Store, Dept, Temperature, etc. (optional)

## 🎓 Learning Resources

- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Pandas Time Series](https://pandas.pydata.org/docs/user_guide/timeseries.html)
- [Streamlit Documentation](https://docs.streamlit.io/)

## 📄 License

This project is open source and available for educational purposes.

## 🤝 Contributing

Feel free to fork, improve, and submit pull requests!

## 📧 Support

For issues or questions, please create an issue in the repository.

---

**Happy Forecasting! 🎯**

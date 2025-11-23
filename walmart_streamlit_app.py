"""
Streamlit App for Walmart Sales Prediction
Interactive dashboard for sales forecasting
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Walmart Sales Forecasting",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 5px;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_models_and_data():
    """Load trained models and data"""
    try:
        with open('all_models.pkl', 'rb') as f:
            trained_models = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('feature_names.pkl', 'rb') as f:
            feature_names = pickle.load(f)
        
        df = pd.read_csv('walmart_features.csv')
        df['Date'] = pd.to_datetime(df['Date'])
        
        results_df = pd.read_csv('model_results.csv')
        
        return trained_models, df, results_df, scaler, feature_names
    except FileNotFoundError as e:
        st.error(f"Required files not found. Please run the training scripts first. Error: {e}")
        return None, None, None, None, None

def create_time_features(dates_df):
    """Create time-based features from dates"""
    dates_df['Year'] = dates_df['Date'].dt.year
    dates_df['Month'] = dates_df['Date'].dt.month
    dates_df['Day'] = dates_df['Date'].dt.day
    dates_df['Week'] = dates_df['Date'].dt.isocalendar().week
    dates_df['DayOfWeek'] = dates_df['Date'].dt.dayofweek
    dates_df['DayOfYear'] = dates_df['Date'].dt.dayofyear
    dates_df['Quarter'] = dates_df['Date'].dt.quarter
    dates_df['IsWeekend'] = (dates_df['DayOfWeek'] >= 5).astype(int)
    dates_df['Month_Sin'] = np.sin(2 * np.pi * dates_df['Month'] / 12)
    dates_df['Month_Cos'] = np.cos(2 * np.pi * dates_df['Month'] / 12)
    dates_df['Week_Sin'] = np.sin(2 * np.pi * dates_df['Week'] / 52)
    dates_df['Week_Cos'] = np.cos(2 * np.pi * dates_df['Week'] / 52)
    return dates_df

def main():
    st.title("🛒 Walmart Sales Forecasting Dashboard")
    st.markdown("---")
    
    # Load data
    with st.spinner("Loading models and data..."):
        trained_models, df, results_df, scaler, feature_names = load_models_and_data()
    
    if df is None:
        st.stop()
    
    # Sidebar
    st.sidebar.header("⚙️ Configuration")
    
    # Select model
    model_names = list(trained_models.keys())
    selected_model = st.sidebar.selectbox("Select Model", model_names, index=model_names.index('Random Forest') if 'Random Forest' in model_names else 0)
    
    # Date range for analysis
    st.sidebar.subheader("Date Range")
    min_date = df['Date'].min().date()
    max_date = df['Date'].max().date()
    
    date_range = st.sidebar.date_input(
        "Select Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
    
    # Future prediction periods
    st.sidebar.subheader("Future Predictions")
    future_periods = st.sidebar.slider("Number of Future Weeks", 1, 52, 12)
    
    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Overview", "📈 Performance", "🔮 Predictions", "📉 Visualizations", "📋 Data"])
    
    # Tab 1: Overview
    with tab1:
        st.header("Dataset Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Records", f"{len(df):,}")
        with col2:
            st.metric("Date Range", f"{(df['Date'].max() - df['Date'].min()).days} days")
        with col3:
            st.metric("Average Sales", f"${df['Weekly_Sales'].mean():,.2f}")
        with col4:
            st.metric("Total Sales", f"${df['Weekly_Sales'].sum():,.2f}")
        
        st.markdown("---")
        
        # Sales over time
        st.subheader("📈 Sales Trend Over Time")
        
        fig, ax = plt.subplots(figsize=(14, 5))
        df_sorted = df.sort_values('Date')
        ax.plot(df_sorted['Date'], df_sorted['Weekly_Sales'], linewidth=2, color='steelblue')
        ax.fill_between(df_sorted['Date'], df_sorted['Weekly_Sales'], alpha=0.3, color='steelblue')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Weekly Sales', fontsize=12)
        ax.set_title('Weekly Sales Over Time', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        st.pyplot(fig)
        
        # Sales statistics by month
        st.subheader("📊 Monthly Sales Statistics")
        
        df['Month'] = df['Date'].dt.month
        monthly_stats = df.groupby('Month')['Weekly_Sales'].agg(['mean', 'sum', 'std']).round(2)
        monthly_stats.columns = ['Average Sales', 'Total Sales', 'Std Deviation']
        monthly_stats.index = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][:len(monthly_stats)]
        
        st.dataframe(monthly_stats, use_container_width=True)
    
    # Tab 2: Model Performance
    with tab2:
        st.header("Model Performance Comparison")
        
        # Display results table
        test_results = results_df[results_df['Model'].str.contains('Test')].copy()
        test_results['Model'] = test_results['Model'].str.replace(' (Test)', '')
        test_results = test_results.round(4)
        
        st.dataframe(test_results, use_container_width=True)
        
        st.markdown("---")
        
        # Visualize metrics
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("R² Score Comparison")
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.barh(test_results['Model'], test_results['R2_Score'], color='steelblue')
            ax.set_xlabel('R² Score')
            ax.set_title('Model R² Score (Higher is Better)')
            ax.grid(True, alpha=0.3, axis='x')
            st.pyplot(fig)
        
        with col2:
            st.subheader("RMSE Comparison")
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.barh(test_results['Model'], test_results['RMSE'], color='coral')
            ax.set_xlabel('RMSE')
            ax.set_title('Model RMSE (Lower is Better)')
            ax.grid(True, alpha=0.3, axis='x')
            st.pyplot(fig)
        
        # Selected model performance
        st.markdown("---")
        st.subheader(f"📊 {selected_model} Performance")
        
        model_test_metrics = test_results[test_results['Model'] == selected_model].iloc[0]
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("R² Score", f"{model_test_metrics['R2_Score']:.4f}")
        with col2:
            st.metric("RMSE", f"${model_test_metrics['RMSE']:,.2f}")
        with col3:
            st.metric("MAE", f"${model_test_metrics['MAE']:,.2f}")
        with col4:
            st.metric("MAPE", f"{model_test_metrics['MAPE']:.2f}%")
    
    # Tab 3: Predictions
    with tab3:
        st.header("🔮 Future Sales Predictions")
        
        if st.button("Generate Predictions", type="primary"):
            with st.spinner("Generating predictions..."):
                # Get last known date and data
                last_date = df['Date'].max()
                future_dates = [last_date + timedelta(weeks=i) for i in range(1, future_periods + 1)]
                
                # Prepare features (simplified version)
                future_df = pd.DataFrame({'Date': future_dates})
                future_df = create_time_features(future_df)
                
                # Use last known values for lag features
                last_sales = df['Weekly_Sales'].iloc[-12:].values
                
                for fname in feature_names:
                    if fname not in future_df.columns:
                        if 'Lag' in fname or 'Rolling' in fname or 'Diff' in fname:
                            future_df[fname] = last_sales.mean() if len(last_sales) > 0 else 0
                        elif fname in df.columns:
                            future_df[fname] = df[fname].iloc[-1] if df[fname].dtype in [np.int64, np.float64] else 0
                        else:
                            future_df[fname] = 0
                
                future_features = future_df[feature_names]
                future_features_scaled = scaler.transform(future_features)
                
                # Make predictions
                model = trained_models[selected_model]['model']
                predictions = model.predict(future_features_scaled)
                
                # Create results dataframe
                pred_df = pd.DataFrame({
                    'Date': future_dates,
                    'Predicted Sales': predictions,
                    'Month': [d.strftime('%B') for d in future_dates],
                    'Week': [d.isocalendar()[1] for d in future_dates]
                })
                
                st.success("Predictions generated successfully!")
                
                # Display predictions
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Average Predicted Sales", f"${predictions.mean():,.2f}")
                with col2:
                    st.metric("Min Predicted Sales", f"${predictions.min():,.2f}")
                with col3:
                    st.metric("Max Predicted Sales", f"${predictions.max():,.2f}")
                
                st.markdown("---")
                
                # Plot predictions
                fig, ax = plt.subplots(figsize=(14, 6))
                
                # Historical data (last 50 points)
                recent_df = df.sort_values('Date').tail(50)
                ax.plot(recent_df['Date'], recent_df['Weekly_Sales'], 
                       label='Historical Sales', linewidth=2, color='blue', alpha=0.7)
                
                # Predictions
                ax.plot(pred_df['Date'], pred_df['Predicted Sales'], 
                       label='Predicted Sales', linewidth=2, color='red', linestyle='--', marker='o')
                
                ax.axvline(x=last_date, color='green', linestyle='--', 
                          linewidth=2, label='Prediction Start', alpha=0.7)
                
                ax.set_xlabel('Date', fontsize=12)
                ax.set_ylabel('Weekly Sales', fontsize=12)
                ax.set_title(f'{selected_model} - Future Sales Predictions', fontsize=14, fontweight='bold')
                ax.legend()
                ax.grid(True, alpha=0.3)
                plt.xticks(rotation=45)
                st.pyplot(fig)
                
                st.markdown("---")
                st.subheader("Detailed Predictions")
                st.dataframe(pred_df.round(2), use_container_width=True)
                
                # Download button
                csv = pred_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Predictions as CSV",
                    data=csv,
                    file_name=f"walmart_predictions_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv"
                )
    
    # Tab 4: Visualizations
    with tab4:
        st.header("📉 Data Visualizations")
        
        # Actual vs Predicted (Test Set)
        st.subheader("Actual vs Predicted Sales (Test Set)")
        
        test_size = 0.2
        split_idx = int(len(df) * (1 - test_size))
        y_test = df.sort_values('Date')['Weekly_Sales'].iloc[split_idx:].values
        y_pred = trained_models[selected_model]['test_pred']
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Scatter plot
        ax1.scatter(y_test, y_pred, alpha=0.5, s=30)
        ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                'r--', lw=2, label='Perfect Prediction')
        ax1.set_xlabel('Actual Sales')
        ax1.set_ylabel('Predicted Sales')
        ax1.set_title(f'{selected_model} - Actual vs Predicted')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Residuals
        residuals = y_test - y_pred
        ax2.scatter(y_pred, residuals, alpha=0.5, s=30)
        ax2.axhline(y=0, color='r', linestyle='--', lw=2)
        ax2.set_xlabel('Predicted Sales')
        ax2.set_ylabel('Residuals')
        ax2.set_title('Residual Plot')
        ax2.grid(True, alpha=0.3)
        
        st.pyplot(fig)
        
        # Sales distribution
        st.markdown("---")
        st.subheader("Sales Distribution")
        
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(df['Weekly_Sales'], bins=50, color='steelblue', alpha=0.7, edgecolor='black')
        ax.set_xlabel('Weekly Sales')
        ax.set_ylabel('Frequency')
        ax.set_title('Distribution of Weekly Sales')
        ax.grid(True, alpha=0.3, axis='y')
        st.pyplot(fig)
    
    # Tab 5: Data Explorer
    with tab5:
        st.header("📋 Data Explorer")
        
        # Filter data by date range
        if len(date_range) == 2:
            mask = (df['Date'].dt.date >= date_range[0]) & (df['Date'].dt.date <= date_range[1])
            filtered_df = df[mask]
        else:
            filtered_df = df
        
        st.subheader(f"Showing {len(filtered_df):,} records")
        
        # Display options
        show_columns = st.multiselect(
            "Select columns to display",
            df.columns.tolist(),
            default=['Date', 'Weekly_Sales'] + [col for col in df.columns if col not in ['Date', 'Weekly_Sales']][:5]
        )
        
        if show_columns:
            st.dataframe(filtered_df[show_columns].sort_values('Date', ascending=False), use_container_width=True)
        
        # Download filtered data
        csv = filtered_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Filtered Data as CSV",
            data=csv,
            file_name=f"walmart_data_filtered_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )

if __name__ == "__main__":
    main()

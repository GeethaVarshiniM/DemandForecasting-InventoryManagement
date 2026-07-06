import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def preprocess_sales_data(df, target_col='Sales', date_col='Date', product_col=None):
    """
    Preprocess sales data for modeling.
    """
    df = df.copy()
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(by=date_col)
        # Extract basic time features
        df['Year'] = df[date_col].dt.year
        df['Month'] = df[date_col].dt.month
        df['Day'] = df[date_col].dt.day
        df['DayOfWeek'] = df[date_col].dt.dayofweek
        df['DaysSinceStart'] = (df[date_col] - df[date_col].min()).dt.days
    else:
        raise ValueError(f"Column '{date_col}' not found in dataframe.")
    
    # Handle missing values
    df = df.ffill().bfill()
    
    # Identify feature columns
    features = [col for col in df.columns if col not in [date_col, target_col]]
    
    X = df[features]
    X_encoded = pd.get_dummies(X, drop_first=True)
    y = df[target_col]
    
    return X_encoded, y, df, X_encoded.columns

def train_and_evaluate_models(X, y):
    """
    Train Linear Regression, Random Forest, and XGBoost models.
    Compare their performance.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)
    
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(random_state=42, n_estimators=100),
        'XGBoost': XGBRegressor(random_state=42, n_estimators=100)
    }
    
    results = {}
    best_model_name = None
    best_model = None
    best_score = float('inf')
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)
        
        results[name] = {
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2,
            'Model': model
        }
        
        if rmse < best_score:
            best_score = rmse
            best_model_name = name
            best_model = model
            
    return results, best_model_name, best_model

def forecast_future(best_model, original_df, target_col, date_col, product_col, expected_cols, periods=30):
    """
    Forecast future sales at the product level.
    """
    last_date = original_df[date_col].max()
    future_dates = [last_date + pd.Timedelta(days=i) for i in range(1, periods + 1)]
    
    if product_col and product_col in original_df.columns:
        # Get the latest features for each unique product
        last_rows = original_df.drop_duplicates(subset=[product_col], keep='last').copy()
        
        future_rows = []
        for date in future_dates:
            for _, row in last_rows.iterrows():
                new_row = row.copy()
                new_row[date_col] = date
                new_row['Year'] = date.year
                new_row['Month'] = date.month
                new_row['Day'] = date.day
                new_row['DayOfWeek'] = date.dayofweek
                new_row['DaysSinceStart'] = (date - original_df[date_col].min()).days
                future_rows.append(new_row)
                
        future_df = pd.DataFrame(future_rows)
    else:
        # Fallback if no product column is specified
        last_row = original_df.iloc[-1].copy()
        future_rows = []
        for date in future_dates:
            new_row = last_row.copy()
            new_row[date_col] = date
            new_row['Year'] = date.year
            new_row['Month'] = date.month
            new_row['Day'] = date.day
            new_row['DayOfWeek'] = date.dayofweek
            new_row['DaysSinceStart'] = (date - original_df[date_col].min()).days
            future_rows.append(new_row)
        future_df = pd.DataFrame(future_rows)

    # Prepare features for prediction
    features = [col for col in future_df.columns if col not in [date_col, target_col]]
    X_future = future_df[features]
    X_future_encoded = pd.get_dummies(X_future, drop_first=True)
    
    # Align columns to match the training data exactly
    X_future_encoded = X_future_encoded.reindex(columns=expected_cols, fill_value=0)
    
    predictions = best_model.predict(X_future_encoded)
    
    result_df = pd.DataFrame({
        'ForecastDate': future_df[date_col],
        'PredictedSales': np.maximum(0, np.round(predictions)).astype(int)
    })
    
    if product_col and product_col in future_df.columns:
        result_df['ProductID'] = future_df[product_col]
        
    return result_df

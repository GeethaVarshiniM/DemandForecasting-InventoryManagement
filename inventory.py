import pandas as pd

def process_inventory(inventory_df, forecast_df, inv_product_col, lead_time_days=7, safety_stock_factor=1.5):
    """
    Generate inventory recommendations based on current inventory and product-level sales forecast.
    """
    recommendations = []
    
    # If the forecast has product level details
    has_product_forecast = 'ProductID' in forecast_df.columns
    
    # Calculate daily sales rate from forecast
    if has_product_forecast:
        # Group by product to get total forecast per product, then divide by number of days
        days_forecasted = forecast_df['ForecastDate'].nunique()
        product_forecast = forecast_df.groupby('ProductID')['PredictedSales'].sum().reset_index()
        product_forecast['DailySalesRate'] = product_forecast['PredictedSales'] / days_forecasted
        
        # Create a dictionary for quick lookup
        rate_lookup = dict(zip(product_forecast['ProductID'], product_forecast['DailySalesRate']))
    else:
        # Fallback to simple average
        avg_daily_sales = forecast_df['PredictedSales'].sum() / forecast_df['ForecastDate'].nunique()
        rate_lookup = {}
        
    for index, row in inventory_df.iterrows():
        product_id = row.get(inv_product_col, f'Product_{index}')
        
        # Try to find 'CurrentStock' or similar column
        stock_cols = [c for c in inventory_df.columns if 'stock' in c.lower() or 'qty' in c.lower() or 'quantity' in c.lower()]
        current_stock = row[stock_cols[0]] if stock_cols else 0
        
        # Get daily sales rate
        if has_product_forecast and product_id in rate_lookup:
            product_daily_sales = rate_lookup[product_id]
        else:
            product_daily_sales = row.get('DailySalesRate', avg_daily_sales / len(inventory_df) if not has_product_forecast else 0.0)
            
        # Ensure we don't have negative sales rates messing up reorder points
        product_daily_sales = max(0, product_daily_sales)
        
        reorder_point = (product_daily_sales * lead_time_days) * safety_stock_factor
        
        if current_stock <= reorder_point:
            order_quantity = max(0, reorder_point - current_stock + (product_daily_sales * lead_time_days))
            status = "Reorder Needed"
        else:
            order_quantity = 0
            status = "Stock Sufficient"
            
        recommendations.append({
            'ProductID': product_id,
            'CurrentStock': int(current_stock),
            'ForecastedDailySales': int(round(product_daily_sales)),
            'ReorderPoint': int(round(reorder_point)),
            'SuggestedOrderQty': int(round(order_quantity)),
            'Status': status
        })
            
    return pd.DataFrame(recommendations)

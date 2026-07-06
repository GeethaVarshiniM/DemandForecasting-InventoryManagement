import streamlit as st
import pandas as pd

from ml_pipeline import preprocess_sales_data, train_and_evaluate_models, forecast_future
from inventory import process_inventory
from ai_explainer import generate_business_explanation

st.set_page_config(page_title="AI Sales & Inventory Forecaster", layout="wide")

st.title("📈 AI Sales & Inventory Forecaster")
st.markdown("Forecast sales, optimize inventory, and get AI-driven business insights using Gemini 2.5 Flash.")

# Sidebar for API Key
st.sidebar.header("Configuration")
api_key = st.sidebar.text_input("Gemini API Key", type="password", help="Enter your Google Gemini API Key for business explanations.")

# Step 1: Upload Data
st.header("1. Upload Sales Data")
sales_file = st.file_uploader("Upload Sales CSV", type=['csv'])

if sales_file is not None:
    sales_df = pd.read_csv(sales_file)
    st.write("Preview of Sales Data:", sales_df.head())
    
    col1, col2, col3 = st.columns(3)
    with col1:
        date_col = st.selectbox("Select Date Column", sales_df.columns, index=0 if 'Date' in sales_df.columns else 0)
    with col2:
        default_target_idx = list(sales_df.columns).index('Sales') if 'Sales' in sales_df.columns else len(sales_df.columns)-1
        target_col = st.selectbox("Select Target (Sales) Column", sales_df.columns, index=default_target_idx)
    with col3:
        # Add a "None" option if they don't want product level
        product_options = ["None"] + list(sales_df.columns)
        default_prod_idx = 0
        
        # Try to auto-select a product column if it exists
        for i, col_name in enumerate(product_options):
            if col_name.lower() in ['product', 'item', 'productid', 'item_name']:
                default_prod_idx = i
                break
                
        product_col_selection = st.selectbox("Select Product Column", product_options, index=default_prod_idx)
        product_col = None if product_col_selection == "None" else product_col_selection
    
    if st.button("Run ML Pipeline"):
        with st.spinner("Preprocessing Data & Training Models (this may take a moment for many products)..."):
            try:
                # Step 2: Preprocess
                X, y, processed_df, expected_cols = preprocess_sales_data(sales_df, target_col, date_col, product_col)
                
                # Step 3 & 4: Train and Evaluate
                results, best_model_name, best_model = train_and_evaluate_models(X, y)
                
                st.header("2. Model Evaluation")
                st.success(f"Best Model Selected: **{best_model_name}**")
                
                metrics_df = pd.DataFrame(results).T[['MAE', 'RMSE', 'R2']]
                st.dataframe(metrics_df.style.highlight_min(subset=['RMSE', 'MAE'], color='lightgreen').highlight_max(subset=['R2'], color='lightgreen'))
                
                # Step 5 & 6: Forecast
                st.header("3. Sales Forecast")
                forecast_periods = st.slider("Forecast Horizon (Days)", 7, 90, 30)
                forecast_df = forecast_future(best_model, processed_df, target_col, date_col, product_col, expected_cols, periods=forecast_periods)
                
                # Show forecast dataframe instead of plotting
                st.dataframe(forecast_df)
                
                # Save in session state for next steps
                st.session_state['forecast_df'] = forecast_df
                st.session_state['best_model_name'] = best_model_name
                st.session_state['pipeline_run'] = True
                
            except Exception as e:
                st.error(f"Error during ML Pipeline execution: {str(e)}")

# Only show Inventory section if pipeline has run
if st.session_state.get('pipeline_run'):
    st.header("4. Upload Inventory Data")
    inventory_file = st.file_uploader("Upload Current Inventory CSV", type=['csv'])
    
    if inventory_file is not None:
        inventory_df = pd.read_csv(inventory_file)
        st.write("Preview of Inventory Data:", inventory_df.head())
        
        # Try to auto-select a product column if it exists
        default_inv_prod_idx = 0
        for i, col_name in enumerate(inventory_df.columns):
            if col_name.lower() in ['product', 'item', 'productid', 'item_name']:
                default_inv_prod_idx = i
                break
                
        inv_product_col = st.selectbox("Select Product Column in Inventory", inventory_df.columns, index=default_inv_prod_idx)
        
        if st.button("Generate Recommendations"):
            with st.spinner("Calculating Inventory Needs..."):
                forecast_df = st.session_state['forecast_df']
                recs_df = process_inventory(inventory_df, forecast_df, inv_product_col)
                
                st.header("5. Inventory Recommendations")
                st.dataframe(recs_df)
                
                st.session_state['recs_df'] = recs_df
                st.session_state['inventory_run'] = True

if st.session_state.get('inventory_run'):
    st.header("6. AI Business Explanation")
    if st.button("Generate Insights with Gemini 2.5 Flash"):
        if not api_key:
            st.warning("Please enter your Gemini API Key in the sidebar.")
        else:
            with st.spinner("Generating Insights..."):
                explanation = generate_business_explanation(
                    api_key, 
                    None, 
                    st.session_state['best_model_name'], 
                    st.session_state['forecast_df'], 
                    st.session_state['recs_df']
                )
                
                st.info(explanation)

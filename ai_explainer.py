import google.generativeai as genai
import os

def generate_business_explanation(api_key, model_results, best_model_name, forecast_df, inventory_recs_df):
    """
    Use Google Gemini 2.5 Flash to generate a business explanation.
    """
    if not api_key:
        return "API Key not provided. Cannot generate AI explanation."
        
    try:
        genai.configure(api_key=api_key)
        
        # Ensure we're using the requested model
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        # Prepare a summary of the data for the prompt
        total_forecast = forecast_df['PredictedSales'].sum()
        days_forecasted = len(forecast_df)
        
        reorder_items = inventory_recs_df[inventory_recs_df['Status'] == 'Reorder Needed']
        
        prompt = f"""
        You are an expert business analyst and supply chain consultant.
        I have just run a machine learning pipeline for sales forecasting and inventory management.
        
        Here are the key results:
        1. Model Performance: We tested Linear Regression, Random Forest, and XGBoost. 
           The best performing model was {best_model_name} based on its Root Mean Squared Error (RMSE).
        2. Sales Forecast: The model predicts a total of {total_forecast:.2f} sales over the next {days_forecasted} days.
        3. Inventory Status: Out of {len(inventory_recs_df)} products checked, {len(reorder_items)} currently need to be reordered to avoid stockouts.
        
        Please provide a concise, professional business summary (in 3-4 paragraphs) explaining:
        - What these results mean for the business.
        - Why using {best_model_name} gives us confidence in the forecast.
        - Strategic recommendations on how to handle the inventory reordering.
        """
        
        response = model.generate_content(prompt)
        return response.text
        
    except Exception as e:
        return f"An error occurred while generating the explanation: {str(e)}"

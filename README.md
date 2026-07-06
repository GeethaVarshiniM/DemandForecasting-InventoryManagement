# AI-Powered Sales Forecasting and Inventory Recommendation System

An end-to-end Machine Learning application that forecasts future product sales, generates inventory recommendations, and provides AI-powered business insights using Google Gemini.

---

## Overview

This project helps retail businesses predict future product demand using historical sales data and automatically recommends inventory reorder quantities to reduce the risk of stock shortages and overstocking.

The application compares multiple Machine Learning models, selects the best-performing model based on evaluation metrics, forecasts future sales, and generates business-friendly explanations using Google's Gemini API.

---

## Features

- Upload historical sales data (CSV)
- Automatic data preprocessing
- Dynamic column mapping
- Feature engineering from date columns
- Product-level sales forecasting
- Multiple ML model comparison
  - Linear Regression
  - Random Forest Regressor
  - XGBoost Regressor
- Automatic best model selection
- Inventory recommendation based on forecasted demand
- AI-generated business insights using Google Gemini
- Interactive Streamlit interface

---

## Tech Stack

### Programming Language
- Python 3

### Frontend
- Streamlit

### Machine Learning
- Scikit-learn
- XGBoost

### Data Processing
- Pandas
- NumPy

### AI Integration
- Google Gemini API

---

## Project Structure

```
AI-Sales-Forecasting/
│
├── app.py
├── ml_pipeline.py
├── inventory.py
├── ai_explainer.py
├── requirements.txt
├── README.md
│
├── datasets/
│   ├── Retail_Sales_Dataset.xlsx
│   └── Inventory_CurrentStock.csv
│
└── models/
```

---

## Workflow

```
Historical Sales Data
        │
        ▼
Data Preprocessing
        │
        ▼
Feature Engineering
        │
        ▼
Train ML Models
        │
        ▼
Model Evaluation
(MAE, RMSE, R²)
        │
        ▼
Best Model Selection
        │
        ▼
Future Sales Forecast
        │
        ▼
Inventory Recommendation
        │
        ▼
Google Gemini API
        │
        ▼
Business Insights
```

---

## Machine Learning Models

The application trains and compares the following regression models:

- Linear Regression
- Random Forest Regressor
- XGBoost Regressor

The best-performing model is automatically selected using:

- RMSE
- MAE
- R² Score

---

## Feature Engineering

The application automatically extracts:

- Year
- Month
- Day
- Day of Week
- Days Since Start

Categorical variables such as product names are converted using One-Hot Encoding.

---

## Inventory Recommendation Logic

The system compares:

- Forecasted Daily Sales
- Current Inventory

It calculates:

- Reorder Point
- Suggested Order Quantity
- Inventory Status

---

## AI Business Insights

Google Gemini generates:

- Sales trend summaries
- Inventory recommendations
- Business insights
- Restocking suggestions
- Forecast explanations

---

## Installation

Clone the repository

```bash
git clone https://github.com/your-username/AI-Sales-Forecasting.git
```

Navigate to the project directory

```bash
cd AI-Sales-Forecasting
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app.py
```

---

## Input Files

### Sales Dataset

Required columns:

- Date
- Product
- Quantity (Sales)
- Unit Price (Optional)

### Inventory Dataset

Required columns:

| Product | CurrentStock |
|----------|-------------|

---

## Future Enhancements

- Multi-store forecasting
- Weather-based demand prediction
- Seasonal forecasting
- Email notifications
- Cloud deployment
- REST API integration
- Sales dashboard
- Automated report generation

---

## Author

Developed as a Final Year B.Tech Machine Learning Project.

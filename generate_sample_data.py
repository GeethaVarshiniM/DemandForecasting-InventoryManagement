import pandas as pd
import numpy as np

# 1. Generate Sample Sales Data with distinct Products
dates = pd.date_range(start='2023-01-01', end='2024-01-01', freq='D')
np.random.seed(42)

products = ['Printer', 'Laptop', 'Monitor', 'Keyboard', 'Mouse']
sales_records = []

for date in dates:
    for product in products:
        # Give each product a different baseline and growth trend
        days_passed = (date - dates.min()).days
        
        if product == 'Laptop':
            baseline = 150
            trend = days_passed * 0.3  # Fast growing
        elif product == 'Printer':
            baseline = 80
            trend = days_passed * 0.1  # Slow growing
        elif product == 'Monitor':
            baseline = 120
            trend = days_passed * 0.2
        elif product == 'Keyboard':
            baseline = 300
            trend = days_passed * -0.1 # Declining sales
        else: # Mouse
            baseline = 400
            trend = days_passed * 0.05
            
        noise = np.random.normal(0, 10)
        sales = max(0, int(baseline + trend + noise))
        
        sales_records.append({
            'Date': date,
            'Product': product,
            'Sales': sales
        })

sales_df = pd.DataFrame(sales_records)
sales_df.to_csv('sample_sales.csv', index=False)
print("Created sample_sales.csv with Product column.")

# 2. Generate Sample Inventory Data
inventory_df = pd.DataFrame({
    'Product': products,
    'CurrentStock': [1000, 500, 800, 2500, 3000] # Random current stock
})
inventory_df.to_csv('sample_inventory.csv', index=False)
print("Created sample_inventory.csv with matching Product column.")

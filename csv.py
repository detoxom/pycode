import pandas as pd

data = pd.read_csv("sales_data.csv")

print("Sales Data:")
print(data)

print("\nDataset Information:")
print(data.info())

print("\nStatistical Summary:")
print(data.describe())

total_sales = data["Sales"].sum()
print("\nTotal Sales:", total_sales)

sales_by_product = data.groupby("Product")["Sales"].sum()
print("\nSales by Product:")
print(sales_by_product)

sales_by_region = data.groupby("Region")["Sales"].sum()
print("\nSales by Region:")
print(sales_by_region)

best_product = sales_by_product.idxmax()
print("\nBest Performing Product:", best_product)

best_region = sales_by_region.idxmax()
print("Best Performing Region:", best_region)

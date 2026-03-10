import pandas as pd
import matplotlib.pyplot as plt

sales_df = pd.read_csv("sales_data.csv")
print(sales_df)

monthly_sales = sales_df.groupby("Month")["Sales"].sum()

plt.figure()
plt.plot(monthly_sales.index, monthly_sales.values, marker='o')
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.title("Monthly Sales Trend")
plt.show()

product_sales = sales_df.groupby("Product")["Sales"].sum()

plt.figure()
plt.bar(product_sales.index, product_sales.values)
plt.xlabel("Product")
plt.ylabel("Total Sales")
plt.title("Product-wise Sales Performance")
plt.show()

region_sales = sales_df.groupby("Region")["Sales"].sum()

plt.figure()
plt.pie(region_sales.values, labels=region_sales.index, autopct='%1.1f%%')
plt.title("Region-wise Sales Contribution")
plt.show()

plt.figure()
plt.hist(sales_df["Sales"])
plt.xlabel("Sales Amount")
plt.ylabel("Frequency")
plt.title("Sales Distribution")
plt.show()

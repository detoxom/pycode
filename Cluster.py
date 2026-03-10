import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

data = {
    "CustomerID": [1,2,3,4,5,6,7,8,9,10],
    "AnnualIncome": [15,16,17,25,30,35,40,45,60,65],
    "SpendingScore": [79,76,77,40,60,70,20,30,50,45]
}

df = pd.DataFrame(data)
print(df)

X = df[['AnnualIncome','SpendingScore']]

kmeans = KMeans(n_clusters=3)
kmeans.fit(X)

df['Cluster'] = kmeans.labels_
print(df)

plt.scatter(X['AnnualIncome'], X['SpendingScore'], c=df['Cluster'], s=100)

plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation using Clustering")

plt.show()


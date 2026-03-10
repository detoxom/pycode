import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris

# Load dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)

# Select features (Petal Length & Petal Width work best)
X = df[['petal length (cm)', 'petal width (cm)']]

# Apply K-Means
kmeans = KMeans(n_clusters=3, n_init=10)
kmeans.fit(X)

# Add cluster labels
df['Cluster'] = kmeans.labels_

# Display first 15 rows
print(df.head(15))

# Visualization
plt.figure()
plt.scatter(X.iloc[:,0], X.iloc[:,1], c=df['Cluster'], s=80)

plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.title("Iris Dataset Clustering using K-Means")

plt.show()

pip install pandas matplotlib scikit-learn

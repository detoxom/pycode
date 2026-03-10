# Step 1: Import required libraries
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
import matplotlib.pyplot as plt

data = {
    'Advertisement': [5, 10, 15, 20, 25, 30, 35, 40],
    'Income': [30, 35, 40, 45, 50, 55, 60, 65],
    'Purchase': [0, 0, 0, 1, 1, 1, 1, 1]
}

df = pd.DataFrame(data)

X = df[['Advertisement', 'Income']]
Y = df['Purchase']

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.25, random_state=0
)

model = LogisticRegression()
model.fit(X_train, Y_train)

Y_pred = model.predict(X_test)

cm = confusion_matrix(Y_test, Y_pred)
accuracy = accuracy_score(Y_test, Y_pred)

print("Confusion Matrix:\n", cm)
print("Accuracy:", accuracy)

new_customer = [[28, 52]]  
prediction = model.predict(new_customer)
print("New Customer Purchase Prediction:", prediction)

plt.scatter(df['Advertisement'], df['Purchase'])
plt.xlabel("Advertisement Expenditure")
plt.ylabel("Purchase (0 = No, 1 = Yes)")
plt.title("Logistic Regression - Purchase Prediction")
plt.show()

pip install pandas numpy matplotlib scikit-learn

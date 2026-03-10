import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

data = {
    "Advertisement": [10000,15000,20000,25000,30000,35000,40000],
    "Sales": [25000,30000,38000,42000,48000,52000,60000]
}

df = pd.DataFrame(data)

X = df[['Advertisement']]
Y = df['Sales']

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=0
)

model = LinearRegression()
model.fit(X_train, Y_train)

Y_pred = model.predict(X_test)

print("Intercept:", model.intercept_)
print("Slope:", model.coef_[0])
print("R-Squared:", r2_score(Y_test, Y_pred))
print("Mean Squared Error:", mean_squared_error(Y_test, Y_pred))

new_ad = [[45000]]  
print("Predicted Sales for 45000:", model.predict(new_ad)[0])

plt.scatter(X, Y, color='blue')
plt.plot(X, model.predict(X), color='red')

plt.title("Sales vs Advertisement (Linear Regression)")
plt.xlabel("Advertisement Budget")
plt.ylabel("Sales")

plt.show()


pip install pandas matplotlib scikit-learn

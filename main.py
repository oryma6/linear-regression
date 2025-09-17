# basic machine learning project
# using Linear Regression to predict house prices (using simple madeup dataset)

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. get dataset
# harcoded dateset for noww
data = {
    'Size_in_sqft': [600, 500, 700, 800, 950, 1000, 1050, 1100, 500, 850, 650],  # house sizes
    'Price_in_USD': [130000, 135000, 157000, 175000, 185000, 195000, 200000, 210000, 130000, 190000, 140000]  # prices
}

df = pd.DataFrame(data)  # convert dictionary into a dataframe
print("Dataset:\n", df)

# 2. separate features (X) and target (y)
# X = input (independent variable, inthis case, house size)
# y = output (dependent variable, in this case, price)
X = df[['Size_in_sqft']]  # double brackets to keep X as DataFrame
y = df['Price_in_USD']      # single bracket for series


# 3. split dataset into training and testing sets
# train_test_split splits our data:
# - 80% for training (to teach the model)
# - 20% for testing (to evaluate the model)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# 4. train the Linear Regression model
model = LinearRegression()   # instantiate model object
model.fit(X_train, y_train)  # train (fit) the model on training data



# 5. make predictions
y_pred = model.predict(X_test)  # predict prices for the test set
print("\nPredicted prices:", y_pred)
print("Actual prices:", list(y_test))


# 6. evaluate the model
# using loss function Mean Squared Error (MSE) -> smaller is better
# R^2 Score -> closer to 1 means better
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Squared Error:", mse)
print("R^2 Score:", r2)


# 7. visualize results
plt.scatter(X, y, color='blue', label="Actual Data")        # scatter plot of original data
plt.plot(X, model.predict(X), color='red', label="Line of Best Fit")  # regression line
plt.xlabel("House Size (sqft)")
plt.ylabel("Price (USD)")
plt.legend()
plt.title("Linear Regression - House Price Prediction")
plt.show()


# 8. Predict for a new house
new_house_size = [[1200]]  
predicted_price = model.predict(new_house_size)
print(f"\nPredicted price for 1200 sqft house: ${predicted_price[0]:,.2f}")

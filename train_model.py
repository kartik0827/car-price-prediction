import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Lasso

# Load data
car_dataset = pd.read_csv(r'dataset/car data.csv')

# Encode categorical columns
car_dataset.replace({'Fuel_Type': {'Petrol': 0, 'Diesel': 1, 'CNG': 2}}, inplace=True)
car_dataset.replace({'Seller_Type': {'Dealer': 0, 'Individual': 1}}, inplace=True)
car_dataset.replace({'Transmission': {'Manual': 0, 'Automatic': 1}}, inplace=True)

# Prepare features and target
X = car_dataset.drop(['Car_Name', 'Selling_Price'], axis=1)
Y = car_dataset['Selling_Price']

# Split data
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.1, random_state=2)

# Train Linear Regression model
lin_reg_model = LinearRegression()
lin_reg_model.fit(X_train, Y_train)

# Train Lasso model
lasso_model = Lasso()
lasso_model.fit(X_train, Y_train)

# Save models
with open('models/linear_regression_model.pkl', 'wb') as f:
    pickle.dump(lin_reg_model, f)

with open('models/lasso_model.pkl', 'wb') as f:
    pickle.dump(lasso_model, f)

# Save feature names for later use
with open('models/feature_names.pkl', 'wb') as f:
    pickle.dump(X.columns.tolist(), f)

print("Models trained and saved successfully!")

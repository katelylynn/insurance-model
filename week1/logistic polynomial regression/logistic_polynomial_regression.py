import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import joblib

# Load the dataset
data = pd.read_csv('../../../data/trainingset.csv')

# Step 1: Prepare data for regressor (Non-Zero Claims)
# Prepare data for regression model using only non-zero claims
non_zero_data = data[data['ClaimAmount'] > 0]
X_reg = non_zero_data.drop(columns=['rowIndex', 'ClaimAmount']).values
y_reg = np.log1p(non_zero_data['ClaimAmount'].values)  # Log transformation

# Split data for regression training
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

# Step 2: Scale the data
scaler = StandardScaler()
X_train_reg = scaler.fit_transform(X_train_reg)  # Fit and transform on training data
X_test_reg = scaler.transform(X_test_reg)  # Only transform test data

# Save the scaler for later use
joblib.dump(scaler, 'standard_scaler.pkl')

# Step 3: Apply polynomial features transformation
poly = PolynomialFeatures(degree=3)
X_train_poly = poly.fit_transform(X_train_reg)
X_test_poly = poly.transform(X_test_reg)

# Train the polynomial regression model
regressor = LinearRegression()
regressor.fit(X_train_poly, y_train_reg)

# Save the regressor model and polynomial features transformer
joblib.dump(regressor, 'claim_amount_regressor_model.pkl')
joblib.dump(poly, 'polynomial_features.pkl')

# Step 4: Calculate and display MAE for the regressor using the test split
# Predict on the test set and calculate MAE
y_test_pred = np.expm1(regressor.predict(X_test_poly))  # Reverse the log transformation on predictions
regression_mae = mean_absolute_error(np.expm1(y_test_reg), y_test_pred)
print(f"Regressor MAE on test split: {regression_mae:.4f}")

# Step 5: Predict on New Test Data
# Load new test data
test_data = pd.read_csv('../../../data/testset.csv')

# Drop rowIndex if it exists
if 'rowIndex' in test_data.columns:
    test_data = test_data.drop(columns=['rowIndex'])

# Load the scaler and scale the test data
scaler = joblib.load('standard_scaler.pkl')
X_test_scaled = scaler.transform(test_data.values)

# Load the regressor model and polynomial features transformer
regressor = joblib.load('claim_amount_regressor_model.pkl')
poly = joblib.load('polynomial_features.pkl')

# Apply polynomial features transformation on test data
X_test_poly = poly.transform(X_test_scaled)

# Predict the claim amount for non-zero claims on the new test data
regression_predictions = np.expm1(regressor.predict(X_test_poly))

# Step 6: Save the predictions to a CSV
output = pd.DataFrame({
    'rowIndex': np.arange(len(regression_predictions)),
    'ClaimAmount': regression_predictions
})
output_path = './preds.csv'
output.to_csv(output_path, index=False)

# Path to the saved predictions
print(f"Predictions saved to: {output_path}")

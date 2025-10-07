import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.tree import DecisionTreeClassifier  # Import DecisionTreeClassifier
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, accuracy_score, classification_report, confusion_matrix
import joblib

# Load the dataset
data = pd.read_csv('../../../data/trainingset.csv')

# Step 1: Prepare data for the classifier (binary target: Claim > 0 or not)
data['HasClaim'] = (data['ClaimAmount'] > 0).astype(int)  # Create a binary target for classification

# Prepare the features for classifier (same as for the regressor)
X_class = data.drop(columns=['rowIndex', 'ClaimAmount', 'HasClaim']).values
y_class = data['HasClaim'].values

# Split data for classification training
X_train_class, X_test_class, y_train_class, y_test_class = train_test_split(X_class, y_class, test_size=0.2, random_state=42)

# Step 2: Scale the data (we'll scale both the classifier and regressor)
scaler = StandardScaler()
X_train_class = scaler.fit_transform(X_train_class)
X_test_class = scaler.transform(X_test_class)

# Save the scaler for later use
joblib.dump(scaler, 'standard_scaler.pkl')

# Step 3: Define and train the Decision Tree classifier with class balancing
dt_classifier = DecisionTreeClassifier(random_state=42, class_weight='balanced')  # Use balanced class weight

# Hyperparameter tuning using GridSearchCV
param_grid = {
    'max_depth': [5, 10, 15, None],  # Depth of the tree
    'min_samples_split': [2, 5, 10],  # Minimum samples required to split an internal node
    'min_samples_leaf': [1, 2, 4],  # Minimum samples required at a leaf node
    'max_features': ['auto', 'sqrt', 'log2', None],  # Number of features to consider when looking for the best split
}

grid_search = GridSearchCV(dt_classifier, param_grid, cv=3, scoring='accuracy')  # Use accuracy as the metric for tuning
grid_search.fit(X_train_class, y_train_class)

# Retrieve the best parameters from the grid search
best_dt_classifier = grid_search.best_estimator_
print(f"Best hyperparameters for Decision Tree: {grid_search.best_params_}")

# Step 4: Evaluate the classifier on the test set
y_class_pred = best_dt_classifier.predict(X_test_class)
classification_accuracy = accuracy_score(y_test_class, y_class_pred)
print(f"Decision Tree Classifier Accuracy: {classification_accuracy:.4f}")

# Step 5: Evaluate other metrics like precision, recall, and F1-score
print("Classification Report:")
print(classification_report(y_test_class, y_class_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test_class, y_class_pred))

# Step 6: Check predicted probabilities (for class 1)
y_class_prob = best_dt_classifier.predict_proba(X_test_class)
print("Predicted probabilities for class 1 (claims):")
print(y_class_prob[:, 1])  # Probabilities for class 1 (claims)

# Step 7: Prepare data for regressor (Non-Zero Claims only for those predicted to have a claim)
# Get non-zero claims from the training data
non_zero_data = data[data['ClaimAmount'] > 0]
X_reg = non_zero_data.drop(columns=['rowIndex', 'ClaimAmount', 'HasClaim']).values
y_reg = np.log1p(non_zero_data['ClaimAmount'].values)  # Log transformation

# Split data for regression training
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

# Step 8: Scale the data for regression
X_train_reg = scaler.fit_transform(X_train_reg)  # Fit and transform on training data
X_test_reg = scaler.transform(X_test_reg)  # Only transform test data

# Step 9: Apply polynomial features transformation with degree 2 (for lower complexity)
poly = PolynomialFeatures(degree=2)
X_train_poly = poly.fit_transform(X_train_reg)
X_test_poly = poly.transform(X_test_reg)

# Step 10: Define Lasso regression with a simplified hyperparameter search
params = {'alpha': [0.01, 0.1, 1.0]}  # Simplified alpha range
lasso = Lasso(max_iter=5000)  # Reduce iterations for faster computation
grid_search_lasso = GridSearchCV(lasso, param_grid=params, scoring='neg_mean_absolute_error', cv=3)  # Fewer folds
grid_search_lasso.fit(X_train_poly, y_train_reg)

# Retrieve the best estimator and calculate MAE on the test split
best_lasso = grid_search_lasso.best_estimator_
print(f"Best alpha for Lasso: {best_lasso.alpha}")

# Step 11: Evaluate the best Lasso model on the regression test set
y_test_pred = np.expm1(best_lasso.predict(X_test_poly))  # Reverse log transformation on predictions
regression_mae = mean_absolute_error(np.expm1(y_test_reg), y_test_pred)
print(f"Lasso Regressor MAE on test split: {regression_mae:.4f}")

# Step 12: Save the best Lasso model, classifier, and polynomial features transformer
joblib.dump(best_lasso, 'claim_amount_lasso_regressor_model.pkl')
joblib.dump(best_dt_classifier, 'decision_tree_classifier_model.pkl')  # Save Decision Tree model
joblib.dump(poly, 'polynomial_features.pkl')

# Step 13: Predict on New Test Data (using classifier first)
# Load new test data
test_data = pd.read_csv('../../../data/testset.csv')

# Drop rowIndex if it exists
if 'rowIndex' in test_data.columns:
    test_data = test_data.drop(columns=['rowIndex'])

# Load the scaler and scale the test data
scaler = joblib.load('standard_scaler.pkl')
X_test_scaled = scaler.transform(test_data.values)

# Load the Decision Tree classifier and polynomial features transformer
dt_classifier = joblib.load('decision_tree_classifier_model.pkl')
poly = joblib.load('polynomial_features.pkl')

# Step 14: Classify claims as having a claim or not (using the classifier)
y_class_pred = dt_classifier.predict(X_test_scaled)

# Step 15: For predicted claims (class 1), apply the regression model
# Get the indices where the claim is predicted
claim_indices = np.where(y_class_pred == 1)[0]

# Only apply regression if there are claims predicted (i.e., non-empty claim_indices)
if len(claim_indices) > 0:
    # Extract only the rows with predicted claims
    X_claims = X_test_scaled[claim_indices]
    X_claims_poly = poly.transform(X_claims)

    # Predict the claim amount using the Lasso regressor for claims
    regression_predictions = np.zeros(len(y_class_pred))
    regression_predictions[claim_indices] = np.expm1(best_lasso.predict(X_claims_poly))
else:
    # If no claims are predicted, set all predictions to 0
    regression_predictions = np.zeros(len(y_class_pred))

# Step 16: Save the predictions to a CSV
output = pd.DataFrame({
    'rowIndex': np.arange(len(regression_predictions)),
    'ClaimAmount': regression_predictions
})
output_path = '../../week1submissions/05_logisticlasso.csv'
output.to_csv(output_path, index=False)

# Path to the saved predictions
print(f"Predictions saved to: {output_path}")

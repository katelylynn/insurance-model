import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, mean_absolute_error
import joblib

# ONLY TAKES IN SINGLE CSV, NEEDS TO BE FIXED

# Load the dataset
data = pd.read_csv('../../../data/trainingset.csv')

# Step 1: Prepare data for classifier (Zero vs Non-Zero)
X = data.drop(columns=['rowIndex', 'ClaimAmount']).values  # Drop rowIndex and ClaimAmount from features
y_classifier = (data['ClaimAmount'] > 0).astype(int).values  # 1 if ClaimAmount > 0, else 0

# Split data for classifier training
X_train, X_test, y_train_classifier, y_test_classifier = train_test_split(X, y_classifier, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save the scaler for later use
joblib.dump(scaler, 'standard_scaler.pkl')

# Step 2: Train the Decision Tree Classifier
classifier = DecisionTreeClassifier(random_state=42)
classifier.fit(X_train_scaled, y_train_classifier)

# Evaluate classifier accuracy on the training set
y_pred_train_classifier = classifier.predict(X_train_scaled)
accuracy_train = accuracy_score(y_train_classifier, y_pred_train_classifier)
print(f"Training Classifier Accuracy: {accuracy_train:.4f}")

# Step 3: Calculate MAE on Training Set
# For training, set non-zero claims to 2000 and zero claims to 0
train_classification_predictions = classifier.predict(X_train_scaled)
train_final_predictions = np.where(train_classification_predictions == 1, 2000.0, 0.0)

# Calculate Mean Absolute Error on the training set
mae_train = mean_absolute_error(y_train_classifier, train_final_predictions)
print(f"Training Set Mean Absolute Error (MAE): {mae_train:.4f}")

# Step 4: Evaluate classifier accuracy on the test set
y_pred_classifier = classifier.predict(X_test_scaled)
accuracy_test = accuracy_score(y_test_classifier, y_pred_classifier)
print(f"Test Set Classifier Accuracy: {accuracy_test:.4f}")

# Step 5: Save the classifier model and scaler
joblib.dump(classifier, 'claim_amount_classifier_decision_tree.pkl')

# Step 6: Save the predictions to a CSV in the specified format
# Predict on the test set
test_classification_predictions = classifier.predict(X_test_scaled)
test_final_predictions = np.where(test_classification_predictions == 1, 2000.0, 0.0)

output = pd.DataFrame({
    'rowIndex': np.arange(len(test_final_predictions)),
    'ClaimAmount': test_final_predictions
})
output_path = '../../week1submissions/1_1_9.csv'
output.to_csv(output_path, index=False)

# Path to the saved predictions
print(f"Predictions saved to: {output_path}")

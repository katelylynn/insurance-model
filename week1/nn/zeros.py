import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
import joblib

# Load the dataset
data = pd.read_csv('../../../data/trainingset.csv')

# Step 1: Prepare data for classifier (Zero vs Non-Zero)
X = data.drop(columns=['rowIndex', 'ClaimAmount']).values  # Drop rowIndex and ClaimAmount from features
y_classifier = (data['ClaimAmount'] > 0).astype(int).values  # 1 if ClaimAmount > 0, else 0

# Split data for classifier training
X_train, X_test, y_train_classifier, y_test_classifier = train_test_split(X, y_classifier, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Save the scaler for later use
joblib.dump(scaler, 'standard_scaler.pkl')

# Step 2: Train Classifier with Class Weights
# Calculate class weights for zero and non-zero claims
class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_classifier), y=y_classifier)
class_weight_dict = {i: weight for i, weight in enumerate(class_weights)}

# Define and train the classifier model with dropout
classifier = Sequential([
    Dense(32, input_dim=X_train.shape[1], activation='relu'),
    Dropout(0.2),  # Dropout layer with 50% rate
    Dense(16, activation='relu'),
    Dropout(0.2),  # Dropout layer with 50% rate
    Dense(1, activation='sigmoid')  # Sigmoid for binary classification
])

classifier.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
classifier.fit(X_train, y_train_classifier, epochs=1000, batch_size=32, validation_split=0.2, class_weight=class_weight_dict)

# Save the classifier model
classifier.save('claim_amount_classifier_model.h5')

# Step 3: Train Regression Model on Non-Zero Claims with Log Transformation
# Prepare data for regression model using only non-zero claims
non_zero_data = data[data['ClaimAmount'] > 0]
X_reg = non_zero_data.drop(columns=['rowIndex', 'ClaimAmount']).values
y_reg = np.log1p(non_zero_data['ClaimAmount'].values)  # Log transformation

# Split data for regression training
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
X_train_reg = scaler.transform(X_train_reg)  # Use the same scaler

# Define and train the regression model with dropout
regressor = Sequential([
    Dense(64, input_dim=X_train_reg.shape[1], activation='relu'),
    Dropout(0.2),  # Dropout layer with 50% rate
    Dense(32, activation='relu'),
    Dropout(0.2),  # Dropout layer with 50% rate
    Dense(1, activation='linear')  # Linear for regression
])

regressor.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error', metrics=['mae'])
regressor.fit(X_train_reg, y_train_reg, epochs=1000, batch_size=32, validation_split=0.2)

# Save the regression model
regressor.save('claim_amount_regressor_model.h5')

# Step 4: Predict on New Test Data
# Load new test data
test_data = pd.read_csv('../../../data/testset.csv')

# Drop rowIndex if it exists
if 'rowIndex' in test_data.columns:
    test_data = test_data.drop(columns=['rowIndex'])

# Load the scaler and scale the test data
scaler = joblib.load('standard_scaler.pkl')
X_test_scaled = scaler.transform(test_data.values)

# Load models
classifier = load_model('claim_amount_classifier_model.h5')
regressor = load_model('claim_amount_regressor_model.h5')

# Step 4.1: Predict zero or non-zero claim amount
classification_predictions = (classifier.predict(X_test_scaled) > 0.5).astype(int).flatten()

# Step 4.2: Predict exact claim amount for non-zero cases
# Only predict for samples classified as non-zero
regression_predictions = np.expm1(regressor.predict(X_test_scaled[classification_predictions == 1]).flatten())

# Step 4.3: Combine results
final_predictions = np.zeros(len(test_data))  # Default to zero for all
final_predictions[classification_predictions == 1] = regression_predictions  # Fill in non-zero predictions

# Count and report non-zero predictions
non_zero_count = np.sum(final_predictions > 0)
print(f"Number of non-zero predictions made: {non_zero_count}")

# Step 5: Save the predictions to a CSV in the specified format
output = pd.DataFrame({
    'rowIndex': np.arange(len(final_predictions)),
    'ClaimAmount': final_predictions
})
output_path = './final-pred-to-csv.csv'
output.to_csv(output_path, index=False)

# Path to the saved predictions
output_path

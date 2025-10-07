import pandas as pd
import numpy as np

# Load the CSV file
df = pd.read_csv('../../data/trainingset.csv')  # Replace with your file path

# Assuming you want to calculate MAE for all columns
predictions = df.values  # Get values from CSV as a numpy array

# Create an array of zeros with the same shape
true_values = np.zeros_like(predictions)

# Calculate the absolute differences
absolute_errors = np.abs(predictions - true_values)

# Calculate the MAE
mae = np.mean(absolute_errors)

print(f'Mean Absolute Error: {mae}')

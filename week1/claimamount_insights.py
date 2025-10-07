import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the CSV file (replace 'your_file.csv' with the actual file path)
df = pd.read_csv('../../data/trainnozeros.csv')
print("mean", df.mean(), "\n\n")
df = df[df['ClaimAmount'] < 10000]

# Calculate the minimum and maximum ClaimAmount
min_claim = df['ClaimAmount'].min()
max_claim = df['ClaimAmount'].max()

print(len(df))
print(f"Minimum Claim Amount: {min_claim}")
print(f"Maximum Claim Amount: {max_claim}")

# Create a box plot for ClaimAmount
plt.figure(figsize=(8, 6))
sns.boxplot(x=df['ClaimAmount'])
plt.title('Boxplot of Claim Amount')
plt.xlabel('Claim Amount')
plt.show()

# Plotting the histogram for the entire dataset
plt.figure(figsize=(10, 6))
sns.histplot(df['ClaimAmount'], bins=50, kde=True, color="skyblue")
plt.title("Histogram of Claim Amounts with KDE")
plt.xlabel("Claim Amount")
plt.ylabel("Frequency")
plt.show()

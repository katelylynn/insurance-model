import pandas as pd

# Load the CSV file
file_path = 'testset_new.csv'  # Replace this with the actual path to your CSV file
df = pd.read_csv(file_path)

# Count the rows where ClaimAmount is 0
zero_claims_count = len(df[df['ClaimAmount'] == 0])

print(f'Number of entries where ClaimAmount = 0: {zero_claims_count}')

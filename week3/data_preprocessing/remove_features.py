import pandas as pd


def remove_features(input_csv, output_csv, feature):
    # Load the CSV file into a DataFrame
    df = pd.read_csv(input_csv)

    # Save the updated DataFrame to a new CSV file
    df.drop(columns=[feature], inplace=True)
    df.to_csv(output_csv, index=False)
    print(f"Updated dataset saved to {output_csv}")


# Example usage
remove_features(
    input_csv="../../../data/old/trainbinary_original.csv",
    output_csv="../../../data/trainbinary.csv",
    feature="feature1",
)

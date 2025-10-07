import pandas as pd


def one_hot_encode(input_csv, output_csv, feature):
    # Load the CSV file into a DataFrame
    df = pd.read_csv(input_csv)

    # Check if the feature exists in the DataFrame
    if feature not in df.columns:
        raise ValueError(
            f"The feature '{feature}' does not exist in the dataset.")

    # Perform one-hot encoding
    one_hot = pd.get_dummies(df[feature], prefix=feature)

    # Drop the original feature and add the one-hot encoded columns
    df = pd.concat([df.drop(columns=[feature]), one_hot], axis=1)

    # Save the updated DataFrame to a new CSV file
    df.to_csv(output_csv, index=False)
    print(f"Updated dataset with one-hot encoding saved to {output_csv}")


# Example usage
one_hot_encode(
    input_csv="../../../data/old/trainbinary_original.csv",
    output_csv="../../../data/trainbinary_onehot.csv",
    feature="feature18"
)

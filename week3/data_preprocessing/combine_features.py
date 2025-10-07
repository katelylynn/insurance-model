import pandas as pd


def combine_features(input_csv, output_csv, feature1, feature2,
                     new_feature_name, operation="sum"):
    """
    Combines two features from a CSV file and saves the updated dataset.

    Parameters:
        input_csv (str): Path to the input CSV file.
        output_csv (str): Path to save the updated CSV file.
        feature1 (str): Name of the first feature to combine.
        feature2 (str): Name of the second feature to combine.
        new_feature_name (str): Name for the new combined feature.
        operation (str): Combination operation ('sum', 'average', 'product'). Default is 'sum'.
    """
    # Load the CSV file into a DataFrame
    df = pd.read_csv(input_csv)

    # Check if the specified features exist in the DataFrame
    if feature1 not in df.columns or feature2 not in df.columns:
        raise ValueError(
            f"One or both features '{feature1}' and '{feature2}' do not exist in the dataset.")

    # Combine the features based on the specified operation
    if operation == "sum":
        df[new_feature_name] = df[feature1] + df[feature2]
    elif operation == "average":
        df[new_feature_name] = (df[feature1] + df[feature2]) / 2
    elif operation == "product":
        df[new_feature_name] = df[feature1] * df[feature2]
    else:
        raise ValueError(
            f"Unsupported operation '{operation}'. Choose from 'sum', 'average', or 'product'.")

    # Save the updated DataFrame to a new CSV file
    df.drop(columns=[feature1, feature2], inplace=True)
    df.to_csv(output_csv, index=False)
    print(f"Updated dataset saved to {output_csv}")


# Example usage
combine_features(
    input_csv="../../../data/old/trainbinary_original.csv",
    output_csv="../../../data/trainbinary_average.csv",
    feature1="feature2",
    feature2="feature8",
    new_feature_name="featureX",
    operation="product"  # Choose 'sum', 'average', or 'product'
)

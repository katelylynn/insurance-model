import pickle
import pandas as pd


def load_and_predict(classifier_file, regressor_file, test_csv, output_csv):
    # Load the classifier
    with open(classifier_file, "rb") as f:
        classifier = pickle.load(f)

    # Load the regressor
    with open(regressor_file, "rb") as f:
        regressor = pickle.load(f)

    # Load the test set
    testset = pd.read_csv(test_csv)
    testset_data = testset.drop(columns=['rowIndex', 'feature1'])

    # CLASSIFICATION
    predictions = classifier.predict(testset_data)

    # DATA SPLIT
    nonzero_samples = testset[predictions.astype(bool)]
    zero_samples = testset[~predictions.astype(bool)]

    # REGRESSION
    if not nonzero_samples.empty:
        # Predict ClaimAmount for nonzero samples
        nonzero_predictions = regressor.predict(
            nonzero_samples.drop(columns=['rowIndex']))
        nonzero_samples = nonzero_samples.copy()
        nonzero_samples.loc[:, 'ClaimAmount'] = nonzero_predictions

    # Assign zero ClaimAmount to zero_samples
    zero_samples = zero_samples.copy()
    zero_samples.loc[:, 'ClaimAmount'] = 0.0

    # DATA MERGE
    combined_samples = pd.concat([zero_samples, nonzero_samples])
    combined_samples = combined_samples.sort_values(by='rowIndex')
    combined_samples = combined_samples.filter(
        items=['rowIndex', 'ClaimAmount'])

    # Save the predictions
    combined_samples.to_csv(output_csv, index=False)
    print(f"Predictions saved to {output_csv}")


# Load and predict on the test set
load_and_predict(
    classifier_file="classifier.pkl",
    regressor_file="regressor.pkl",
    test_csv="testset.csv",  # YOUR TEST FILE
    output_csv="3_1_10.csv",  # YOUR OUTPUT FILE
)

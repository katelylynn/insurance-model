import pandas as pd
from sklearn.metrics import mean_absolute_error, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures


def predict_on_split_trainingset(classifier, regressor, data_path,
                                 test_size=0.3, random_state=42):
    """
    Trains a classifier and regressor on a 70-30 split of the dataset and prints evaluation metrics.

    Args:
        classifier: The classifier model for binary classification.
        regressor: The regressor model for predicting non-zero values.
        data_path: Path to the input CSV dataset.
        test_size: Fraction of the dataset to use for testing (default: 0.3).
        random_state: Random state for reproducibility (default: 42).
    """
    # Load and split the dataset
    trainingset = pd.read_csv(data_path)
    if 'rowIndex' not in trainingset.columns:
        raise ValueError("The dataset must contain a 'rowIndex' column.")

    # Perform 70-30 split on the entire dataset
    trainset, testset = train_test_split(trainingset, test_size=test_size,
                                         random_state=random_state)

    # Prepare binary classification data
    trainbinary = trainset.copy()
    trainbinary_data = trainbinary.drop(columns=['rowIndex', 'ClaimAmount'])
    trainbinary_labels = (trainbinary['ClaimAmount'] > 0).astype(int)

    # Train the classifier
    classifier.fit(trainbinary_data, trainbinary_labels)

    # Predict on the test set for classification
    test_data = testset.drop(columns=['rowIndex', 'ClaimAmount'])
    binary_predictions = classifier.predict(test_data)

    # Evaluate F1 score
    test_binary_labels = (testset['ClaimAmount'] > 0).astype(int)
    f1 = f1_score(test_binary_labels, binary_predictions)

    # Split the test set into zero and non-zero samples based on classifier predictions
    nonzero_samples = testset[binary_predictions.astype(bool)]
    zero_samples = testset[~binary_predictions.astype(bool)]

    # Prepare regression data
    trainnozeros = trainset[trainset['ClaimAmount'] > 0].copy()
    trainnozeros_data = trainnozeros.drop(columns=['rowIndex', 'ClaimAmount'])
    trainnozeros_labels = trainnozeros['ClaimAmount']

    # Train the regressor
    regressor.fit(trainnozeros_data, trainnozeros_labels)

    # Predict regression values for the non-zero samples in the test set
    if not nonzero_samples.empty:
        regression_predictions = regressor.predict(
            nonzero_samples.drop(columns=['rowIndex', 'ClaimAmount']))
    else:
        regression_predictions = []

    # Evaluate MAE
    if len(regression_predictions) > 0:
        true_nonzero_values = nonzero_samples['ClaimAmount']
        mae = mean_absolute_error(true_nonzero_values, regression_predictions)
    else:
        mae = None

    return f1, mae


# Example usage
if __name__ == "__main__":
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, \
        ExtraTreesClassifier, ExtraTreesRegressor
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVR
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    from sklearn.linear_model import HuberRegressor, LinearRegression
    from sklearn.gaussian_process import GaussianProcessRegressor
    from xgboost import XGBClassifier

    classifiers = {
        "Extra Trees Classifier": ExtraTreesClassifier(
            class_weight="balanced"),
        "Random Forest Classifier": RandomForestClassifier(
            class_weight="balanced",
            n_estimators=100,
            max_depth=None,
            random_state=42,
        ),
        "Decision Tree Classifier": DecisionTreeClassifier(
            class_weight="balanced"),
        "K Neighbors Classifier": KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
        ),
        "XGB Classifier": XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            random_state=42,
        ),
    }

    regressors = {
        "PolynomialRegression2": make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False),
            LinearRegression()
        ),
    }

    # Iterate over all combinations of classifiers and regressors
    data_path = "../../data/trainingset.csv"
    for clf_name, classifier in classifiers.items():
        for reg_name, regressor in regressors.items():
            print(f"\nClassifier: {clf_name}, Regressor: {reg_name}")
            try:
                f1, mae = predict_on_split_trainingset(
                    classifier=classifier,
                    regressor=regressor,
                    data_path=data_path
                )
                print(f"  F1 Score: {f1:.4f}")
                if mae is not None:
                    print(f"  Mean Absolute Error (MAE): {mae:.4f}")
                else:
                    print("  No non-zero predictions for regression.")
            except Exception as e:
                print(f"  Error: {e}")

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from regressors import regressors, check_scaling
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, \
    ExtraTreesClassifier, VotingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer, mean_absolute_error


def train_classifier(classifier, trainset, testset, output_csv):
    # Prepare train set
    trainset = trainset.drop(columns=['rowIndex'])
    trainset_data = trainset.drop(columns=['ClaimAmount'])  # Features
    trainset_labels = trainset['ClaimAmount']  # Labels

    # Standardize the data (important for PCA)
    # scaler = StandardScaler()
    # trainset_data_scaled = scaler.fit_transform(trainset_data)

    # Apply PCA
    # pca = PCA(n_components=0.95)
    # trainset_data_pca = pca.fit_transform(trainset_data_scaled)

    # Prepare test set
    testset_data = testset.drop(columns=['ClaimAmount', 'rowIndex'])
    # testset_data_scaled = scaler.transform(testset_data)

    # Apply the same PCA transformation to the test set
    # testset_data_pca = pca.transform(testset_data_scaled)

    # Train and predict with the classifier
    classifier.fit(trainset_data, trainset_labels)
    predictions = classifier.predict(testset_data)

    # Add predictions to the test set
    testset['ClaimAmount'] = predictions
    testset_output = testset.filter(items=['rowIndex', 'ClaimAmount'])
    testset_output.to_csv(output_csv, index=False)


def original_mae(y_true, y_pred):
    """
    If using log transformation, converts it back to regular scale.
    """
    y_pred_original = np.expm1(y_pred)  # Inverse of log1p
    y_true_original = np.expm1(y_true)  # Inverse of log1p
    return mean_absolute_error(y_true_original, y_pred_original)


def cv_regressor(data, regressor, num_folds=10, use_scaling=False):
    data = data.drop(columns=['rowIndex'])
    train_data = data.drop(columns=['ClaimAmount'])
    train_labels = data['ClaimAmount']
    # train_labels = np.log1p(train_labels)

    steps = []
    if use_scaling:
        steps.append(('scaler', StandardScaler()))
    steps.append(('regressor', regressor))

    model = Pipeline(steps)

    # Perform cross-validation
    cv_scores = cross_val_score(
        model,
        train_data,
        train_labels,
        cv=num_folds,
        scoring='neg_mean_absolute_error',
    )
    return round(np.mean(cv_scores), 4), round(np.std(cv_scores), 4)


test_size = 0.5

data_trainbinary = pd.read_csv("../../../data/trainbinary_oneless.csv")
trainbinary, testbinary = train_test_split(data_trainbinary,
                                           test_size=test_size,
                                           random_state=42, shuffle=False)

estimators = [
    ('ExtraTreesClassifier', ExtraTreesClassifier(class_weight="balanced")),
    ('RandomForestClassifier', RandomForestClassifier(
        n_estimators=100,  # Number of trees
        max_depth=None,  # Unlimited depth
        random_state=42,  # Ensures reproducibility
        class_weight='balanced'  # Handles class imbalance
    )),
    ('KNeighborsClassifier', KNeighborsClassifier(weights='distance'))
]

train_classifier(
    RandomForestClassifier(
        n_estimators=100,  # Number of trees
        max_depth=None,  # Unlimited depth
        random_state=42,  # Ensures reproducibility
        class_weight="balanced"# Handles class imbalance
    ),
    # ExtraTreesClassifier(class_weight="balanced"),
    # VotingClassifier(estimators=estimators, voting="soft"),
    # KNeighborsClassifier(n_neighbors=5, weights='distance'),
    # MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42),
    trainbinary,
    testbinary,
    "xxx.csv",
)

data_trainset = pd.read_csv("../../../data/trainingset.csv")
_, testset = train_test_split(data_trainset, test_size=test_size,
                              random_state=42, shuffle=False)

classify_preds = pd.read_csv("xxx.csv")
nonzero_preds = classify_preds[classify_preds['ClaimAmount'].astype(bool)]

# Filter rows from csv_1 where rowIndex is in csv_2's rowIndex column
testset_new = testset[testset['rowIndex'].isin(nonzero_preds['rowIndex'])]

# Save the new test set
testset_new.to_csv("testset_new.csv", index=False)


# Run through all regressors
def cv_all_regressors():
    for name, model in regressors.items():
        try:
            print(f"Running cross-validation for: {name}")
            cv_mean, cv_sd = cv_regressor(
                data=testset_new,
                regressor=model,
                use_scaling=check_scaling(name),
            )
            print(f"Model: {name}, Mean: {cv_mean}, SD: {cv_sd}")
        except Exception as e:
            print(f"Model: {name} failed with error: {e}")


cv_all_regressors()

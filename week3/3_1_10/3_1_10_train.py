import pickle

import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures


def train_models(classifier, regressor):
    # CLASSIFICATION
    trainbinary = pd.read_csv('traindata/trainbinary.csv')
    trainbinary.drop(columns=['rowIndex'], inplace=True)

    trainbinary_data = trainbinary.drop(columns=['ClaimAmount'])
    trainbinary_labels = trainbinary['ClaimAmount']

    classifier.fit(trainbinary_data, trainbinary_labels)

    # Save the classifier
    with open("classifier.pkl", "wb") as f:
        pickle.dump(classifier, f)

    # REGRESSION
    trainnozeros = pd.read_csv('traindata/trainnozeros.csv')
    trainnozeros.drop(columns=['rowIndex'], inplace=True)

    trainnozeros_data = trainnozeros.drop(columns=['ClaimAmount'])
    trainnozeros_labels = trainnozeros['ClaimAmount']

    regressor.fit(trainnozeros_data, trainnozeros_labels)

    # Save the regressor
    with open("regressor.pkl", "wb") as f:
        pickle.dump(regressor, f)


# Train and save the models
train_models(
    classifier=RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        random_state=42,
        class_weight={0.0: 1, 1.0: 1},
    ),
    regressor=Pipeline([
        ('poly_features', PolynomialFeatures(degree=4, include_bias=False)),
        ('linear_regression', LinearRegression())
    ]),
)

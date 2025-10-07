from cv_pipeline import cv
from itertools import combinations
from sklearn.ensemble import VotingClassifier, VotingRegressor, \
    StackingClassifier, StackingRegressor, ExtraTreesClassifier, \
    RandomForestClassifier, ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.linear_model import LogisticRegression, Ridge, HuberRegressor
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier

# Define classifiers
classifiers = {
    "Extra Trees Classifier": ExtraTreesClassifier(class_weight="balanced"),
    "Random Forest Classifier": RandomForestClassifier(
        class_weight="balanced",
        n_estimators=100,
        max_depth=None,
        random_state=42,
    ),
    "Decision Tree Classifier": DecisionTreeClassifier(class_weight="balanced"),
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

# Define regressors
regressors = {
    "Gaussian Process Regressor": GaussianProcessRegressor(),
    "Extra Trees Regressor": ExtraTreesRegressor(),
    "SVR Regression": SVR(),
    "Huber Regressor": HuberRegressor(),
    "Decision Tree Regressor": DecisionTreeRegressor(),
}


def check_scaling(name):
    no_scaling = [
        "XGB Classifier",
        "Decision Tree Classifier",
        "Random Forest Classifier",
        "Extra Trees Classifier",
        "Decision Tree Regressor",
        "Gaussian Process Regressor",
        "Extra Trees Regressor",
    ]
    return name not in no_scaling


# Run experiments with combinations of classifiers and regressors
def run_ensemble_experiments(data_path_class, data_path_reg):
    print("\n### Voting Classifier (Soft) ###")
    for combo in combinations(classifiers.items(), 3):
        estimators = [(name, model) for name, model in combo]
        ensemble = VotingClassifier(estimators=estimators, voting="soft")
        mean, std = cv(
            data_path=data_path_class,
            classifier=ensemble,
            metric="f1",
            use_scaling=True,
        )
        print(f"Combo: {[name for name, _ in combo]}, F1: {mean:.4f} ± {std:.4f}")
    #
    print("\n### Voting Regressor ###")
    for combo in combinations(regressors.items(), 3):
        estimators = [(name, model) for name, model in combo]
        ensemble = VotingRegressor(estimators=estimators)
        mean, std = cv(
            data_path=data_path_reg,
            classifier=ensemble,
            metric="neg_mean_absolute_error",
            use_scaling=False,
        )
        print(f"Combo: {[name for name, _ in combo]}, Neg MAE: {mean:.4f} ± {std:.4f}")

    """
    print("\n### Stacking Classifier ###")
    for combo in combinations(classifiers.items(), 3):
        estimators = [(name, model) for name, model in combo]
        final_estimator = LogisticRegression(max_iter=1000, class_weight="balanced")
        ensemble = StackingClassifier(estimators=estimators, final_estimator=final_estimator)
        mean, std = cv(
            data_path=data_path_class,
            classifier=ensemble,
            metric="f1",
            use_scaling=True,
        )
        print(f"Combo: {[name for name, _ in combo]}, F1: {mean:.4f} ± {std:.4f}")

    print("\n### Stacking Regressor ###")
    for combo in combinations(regressors.items(), 3):
        estimators = [(name, model) for name, model in combo]
        final_estimator = Ridge()
        ensemble = StackingRegressor(estimators=estimators, final_estimator=final_estimator)
        mean, std = cv(
            data_path=data_path_reg,
            classifier=ensemble,
            metric="neg_mean_absolute_error",
            use_scaling=False,
        )
        print(f"Combo: {[name for name, _ in combo]}, Neg MAE: {mean:.4f} ± {std:.4f}")
    """

# Example usage
run_ensemble_experiments(
    data_path_class="../../data/trainbinary.csv",
    data_path_reg="../../data/trainnozeros.csv",
)

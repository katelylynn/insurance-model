from imblearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from cv_pipeline import cv

# CLASSIFIER OPTIONS
from sklearn.linear_model import LogisticRegression, RidgeClassifier, \
    SGDClassifier, PassiveAggressiveClassifier
from sklearn.svm import SVC, NuSVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier, RadiusNeighborsClassifier, \
    NearestCentroid
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
    HistGradientBoostingClassifier
)
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
from sklearn.dummy import DummyClassifier
from xgboost import XGBClassifier

# REGRESSOR OPTIONS
from sklearn.linear_model import (LinearRegression, Ridge, Lasso, ElasticNet, Lars, LassoLars,
                                   OrthogonalMatchingPursuit, BayesianRidge, ARDRegression, SGDRegressor,
                                   HuberRegressor, TheilSenRegressor, QuantileRegressor)
from sklearn.svm import SVR, NuSVR, LinearSVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
                               HistGradientBoostingRegressor,
                               BaggingRegressor)
from sklearn.neighbors import KNeighborsRegressor, RadiusNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor

# Base estimators for ensemble classifiers
base_estimators = [
    ('lr', LogisticRegression()),
    ('rf', RandomForestClassifier()),
    ('svc', SVC(probability=True))
]


# Binary classifiers only
binary_classifiers = {
    "XGBClassifier": XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42),
    "LogisticRegression": LogisticRegression(max_iter=1000, solver='saga', class_weight='balanced'),
    "RidgeClassifier": RidgeClassifier(class_weight='balanced'),
    "SGDClassifier": SGDClassifier(class_weight='balanced'),
    "PassiveAggressiveClassifier": PassiveAggressiveClassifier(class_weight='balanced', max_iter=1000),
    # "SVC": SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced'),
    # "NuSVC": NuSVC(nu=0.8, class_weight="balanced"),
    "LinearSVC": LinearSVC(C=1.0, max_iter=10000, class_weight="balanced"),
    "KNeighborsClassifier": KNeighborsClassifier(weights='distance'),
    # "RadiusNeighborsClassifier": RadiusNeighborsClassifier(),
    "NearestCentroid": NearestCentroid(),
    "DecisionTreeClassifier": DecisionTreeClassifier(class_weight="balanced"),
    "RandomForestClassifier": RandomForestClassifier(
        n_estimators=100,  # Number of trees
        max_depth=None,  # Unlimited depth
        random_state=42,  # Ensures reproducibility
        class_weight='balanced'  # Handles class imbalance
    ),
    "ExtraTreesClassifier": ExtraTreesClassifier(class_weight="balanced"),
    "GradientBoostingClassifier": GradientBoostingClassifier(),
    "AdaBoostClassifier": AdaBoostClassifier(),
    "HistGradientBoostingClassifier": HistGradientBoostingClassifier(),
    "GaussianNB": GaussianNB(),
    "BernoulliNB": BernoulliNB(),
    "LinearDiscriminantAnalysis": LinearDiscriminantAnalysis(),
    # "MLPClassifier": MLPClassifier(max_iter=1000),
    "DummyClassifier": DummyClassifier(strategy="most_frequent"),
}


# Regressors
regressors = {
    "XGBRegressor": XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42),
    "LinearRegression": LinearRegression(),
    "PolynomialRegression3": Pipeline([
        ('poly_features', PolynomialFeatures(degree=4, include_bias=False)),
        ('linear_regression', LinearRegression())
    ]),
    "Ridge": Ridge(),
    "Lasso": Lasso(),
    "ElasticNet": ElasticNet(),
    "Lars": Lars(),
    "LassoLars": LassoLars(),
    "OrthogonalMatchingPursuit": OrthogonalMatchingPursuit(),
    "BayesianRidge": BayesianRidge(),
    "ARDRegression": ARDRegression(),
    "SGDRegressor": SGDRegressor(),
    "HuberRegressor": HuberRegressor(),
    "TheilSenRegressor": TheilSenRegressor(),
    "QuantileRegressor": QuantileRegressor(),
    "SVR": SVR(),
    "NuSVR": NuSVR(),
    "LinearSVR": LinearSVR(),
    "DecisionTreeRegressor": DecisionTreeRegressor(),
    "RandomForestRegressor": RandomForestRegressor(),
    "ExtraTreesRegressor": ExtraTreesRegressor(),
    "GradientBoostingRegressor": GradientBoostingRegressor(),
    "HistGradientBoostingRegressor": HistGradientBoostingRegressor(),
    "KNeighborsRegressor": KNeighborsRegressor(),
    "RadiusNeighborsRegressor": RadiusNeighborsRegressor(),
    "GaussianProcessRegressor": GaussianProcessRegressor(),
    "MLPRegressor": MLPRegressor(max_iter=1000),
    "BaggingRegressor": BaggingRegressor(),
}


def check_scaling(name):
    no_scaling = [
        "XGBClassifier",
        "DecisionTreeClassifier",
        "RandomForestClassifier",
        "ExtraTreesClassifier",
        "GradientBoostingClassifier",
        "HistGradientBoostingClassifier",
        "GaussianNB",
        "BernoulliNB",
        "CategoricalNB",
        "MultinomialNB",
        "ComplementNB",
        "DummyClassifier",
        "DecisionTreeRegressor",
        "RandomForestRegressor",
        "ExtraTreesRegressor",
        "GradientBoostingRegressor",
        "HistGradientBoostingRegressor",
        "BaggingRegressor",
        "VotingRegressor",
        "GaussianProcessRegressor",
    ]
    return name not in no_scaling


def run_cvs_helper(models, data_path, metric):
    for name, model in models.items():
        try:
            print(f"Running cross-validation for: {name}")
            cv_mean, cv_sd = cv(
                data_path=data_path,
                classifier=model,
                metric=metric,
                use_scaling=check_scaling(name),
                use_smote=True,
            )
            print(f"Model: {name}, Mean: {cv_mean:.4f}, SD: {cv_sd:.4f}")
        except Exception as e:
            print(f"Model: {name} failed with error: {e}")


def run_all_cvs():
    # run_cvs_helper(binary_classifiers, '../../data/trainbinary.csv', 'f1')
    run_cvs_helper(regressors, '../../data/trainnozeros.csv', 'neg_mean_absolute_error')

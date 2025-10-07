from sklearn.dummy import DummyClassifier
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier

from cv_pipeline import cv
from cv_run_all import run_all_cvs

# CLASSIFIER OPTIONS
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, \
    VotingClassifier, ExtraTreesRegressor
from predict_pipeline import predict_on_test
from sklearn.svm import SVC, NuSVC, LinearSVC

# REGRESSION OPTIONS
from sklearn.linear_model import LinearRegression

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

predict_on_test(
    VotingClassifier(estimators=estimators),
    Pipeline([
        ('poly_features', PolynomialFeatures(degree=4, include_bias=False)),
        ('linear_regression', LinearRegression())
    ]),
    output_csv="xtrfkn_pr.csv"
)


"""
cv_mean, cv_sd = cv(
    RandomForestClassifier(
        n_estimators=100,  # Number of trees
        max_depth=None,  # Unlimited depth
        random_state=42,  # Ensures reproducibility
        class_weight='balanced'  # Handles class imbalance
    )
)
print("mean:", cv_mean, "sd:", cv_sd)
"""

"""
cv_mean, cv_sd = cv(
    data_path='../../data/trainbinary.csv',
    classifier=SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced'),
    metric='f1',
    use_scaling=True,
)
print("mean:", cv_mean, "sd:", cv_sd)
"""


print("========== CLASSIFIERS ==========")
# run_all_cvs()
print("\n")

from imblearn.pipeline import Pipeline

from sklearn.linear_model import (LinearRegression, Ridge, Lasso, ElasticNet,
                                  Lars, LassoLars,
                                  OrthogonalMatchingPursuit, BayesianRidge,
                                  ARDRegression, SGDRegressor,
                                  HuberRegressor, TheilSenRegressor,
                                  QuantileRegressor)
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR, NuSVR, LinearSVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                              GradientBoostingRegressor,
                              HistGradientBoostingRegressor,
                              BaggingRegressor)
from sklearn.neighbors import KNeighborsRegressor, RadiusNeighborsRegressor
from xgboost import XGBRegressor

import lightgbm as lgb

regressors = {
    "LGB": lgb.LGBMRegressor(
        objective='regression',  # Set the objective to regression
        metric='mae',            # Use Mean Absolute Error (MAE) for evaluation
        boosting_type='gbdt',    # Gradient Boosting Decision Tree
        num_leaves=31,           # Number of leaves in the tree (tuneable)
        learning_rate=0.05,      # Learning rate (tuneable)
        n_estimators=100,        # Number of boosting rounds (trees)
        random_state=42
    ),
    "XGBRegressor": XGBRegressor(n_estimators=100, learning_rate=0.1,
                                 random_state=42),
    "LinearRegression": LinearRegression(),
    "PolynomialRegression2": Pipeline([
        ('scaler', StandardScaler()),
        ('poly_features', PolynomialFeatures(degree=2, include_bias=False)),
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
    # "NuSVR": NuSVR(),
    "LinearSVR": LinearSVR(),
    "DecisionTreeRegressor": DecisionTreeRegressor(),
    "RandomForestRegressor": RandomForestRegressor(),
    "ExtraTreesRegressor": ExtraTreesRegressor(),
    "GradientBoostingRegressor": GradientBoostingRegressor(),
    "HistGradientBoostingRegressor": HistGradientBoostingRegressor(),
    "KNeighborsRegressor": KNeighborsRegressor(),
    # "RadiusNeighborsRegressor": RadiusNeighborsRegressor(),
    # "GaussianProcessRegressor": GaussianProcessRegressor(),
    # "MLPRegressor": MLPRegressor(max_iter=1500),
    "BaggingRegressor": BaggingRegressor(),
}


def check_scaling(name):
    no_scaling = [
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

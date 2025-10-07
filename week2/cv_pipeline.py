from sklearn.model_selection import cross_val_score
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


def cv(data_path, classifier, metric, num_folds=10, use_scaling=False,
       use_smote=False):
    # Load and preprocess data
    trainset = pd.read_csv(data_path)
    trainset.drop(columns=['rowIndex'], inplace=True)

    trainset_data = trainset.drop(columns=['ClaimAmount'])
    trainset_labels = trainset['ClaimAmount']

    # Build the model pipeline with optional SMOTE and scaling
    steps = []
    # if use_smote:
    #     steps.append(('smote', SMOTE(random_state=42)))
    if use_scaling:
        steps.append(('scaler', StandardScaler()))
    steps.append(('classifier', classifier))

    # Use imbalanced pipeline to incorporate SMOTE
    model = ImbPipeline(steps)

    # Perform cross-validation
    cv_scores = cross_val_score(
        model,
        trainset_data,
        trainset_labels,
        cv=num_folds,
        scoring=metric
    )
    return round(np.mean(cv_scores), 4), round(np.std(cv_scores), 4)

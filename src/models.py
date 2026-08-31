"""Model pipelines. Everything is CPU-friendly and comes from scikit-learn."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from features import FeatureBuilder

# What a ward clerk could work out from the chart in thirty seconds.
BASELINE_COLUMNS = [
    "number_inpatient", "number_emergency", "time_in_hospital",
    "number_diagnoses", "age_years",
]


def make_baseline():
    return Pipeline([
        ("select", ColumnTransformer([("keep", StandardScaler(), BASELINE_COLUMNS)])),
        ("clf", LogisticRegression(max_iter=1000)),
    ])


def make_logistic(C=1.0):
    encoder = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50)
    prep = ColumnTransformer([
        ("num", StandardScaler(), FeatureBuilder.numeric),
        ("cat", encoder, FeatureBuilder.categorical),
    ])
    return Pipeline([
        ("prep", prep),
        ("clf", LogisticRegression(max_iter=3000, C=C, solver="lbfgs")),
    ])


def make_gbm(**params):
    # HistGradientBoosting wants integer codes plus a mask saying which columns
    # are categorical; unseen levels come through as NaN and get their own bin.
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=np.nan,
        encoded_missing_value=np.nan,
    )
    prep = ColumnTransformer([
        ("num", "passthrough", FeatureBuilder.numeric),
        ("cat", encoder, FeatureBuilder.categorical),
    ])
    mask = np.array(
        [False] * len(FeatureBuilder.numeric) + [True] * len(FeatureBuilder.categorical)
    )
    defaults = dict(
        learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50,
        l2_regularization=1.0, max_iter=400, early_stopping=True,
        validation_fraction=0.1, n_iter_no_change=25, random_state=0,
    )
    defaults.update(params)
    return Pipeline([
        ("prep", prep),
        ("clf", HistGradientBoostingClassifier(categorical_features=mask, **defaults)),
    ])


def feature_names(pipeline):
    """Readable column names coming out of a fitted pipeline's preprocessor."""
    return list(pipeline.named_steps["prep"].get_feature_names_out())

from typing import Tuple, List
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
#
from sklearn.linear_model import *
from sklearn.ensemble import *

# =========================================================
# STEP 1 - LOAD DATASETS
# =========================================================

def load_datasets(
    dataset_path: str
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load training and test datasets.

    Parameters
    ----------
    dataset_path : str
        File path for training dataset.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        train_df : Training dataset
        test_df  : Test dataset
    """

    # TODO:
    # 1. Read dataset CSV file
    # 2. Define training and test DataFrames
    # 3. Return both DataFrames

    pass


# =========================================================
# STEP 2 - DATASET OVERVIEW
# =========================================================

def dataset_overview(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame
) -> None:
    """
    Display basic dataset information.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training dataset.

    test_df : pd.DataFrame
        Test dataset.

    Returns
    -------
    None
    """

    # TODO:
    # 1. Print dataset shapes
    # 2. Display missing values
    # 3. Display basic statistics

    pass


# =========================================================
# STEP 3 - DEFINE FEATURES AND TARGET
# =========================================================

def split_features_target(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_column: str
) -> Tuple[
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.Series
]:
    """
    Separate features and target variable.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training dataset.

    test_df : pd.DataFrame
        Test dataset.

    target_column : str
        Name of target column.

    Returns
    -------
    Tuple[
        pd.DataFrame,
        pd.Series,
        pd.DataFrame,
        pd.Series
    ]
        X_train : Training features
        y_train : Training labels
        X_test  : Test features
        y_test  : Test labels
    """

    # TODO:
    # 1. Split features and labels
    # 2. Return X_train, y_train, X_test, y_test

    pass


# =========================================================
# STEP 4 - IDENTIFY COLUMN TYPES
# =========================================================

def identify_column_types(
    X_train: pd.DataFrame
) -> Tuple[List[str], List[str]]:
    """
    Identify categorical and numerical columns.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training feature dataset.

    Returns
    -------
    Tuple[List[str], List[str]]
        categorical_cols : List of categorical columns
        numeric_cols     : List of numerical columns
    """

    # TODO:
    # 1. Identify categorical columns
    # 2. Identify numerical columns
    # 3. Return both lists

    pass


# =========================================================
# STEP 5 - BUILD PREPROCESSOR
# =========================================================

def build_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str]
) -> ColumnTransformer:
    """
    Create preprocessing pipeline.

    Parameters
    ----------
    numeric_cols : List[str]
        Numerical feature column names.

    categorical_cols : List[str]
        Categorical feature column names.

    Returns
    -------
    ColumnTransformer
        Preprocessing pipeline.
    """

    # TODO:
    # 1. Create numerical pipeline
    # 2. Create categorical pipeline
    # 3. Combine using ColumnTransformer
    # 4. Return preprocessor

    pass


# =========================================================
# STEP 6 - BUILD MODEL PIPELINE
# =========================================================

def build_model(
    preprocessor: ColumnTransformer
) -> Pipeline:
    """
    Create machine learning pipeline.

    Parameters
    ----------
    preprocessor : ColumnTransformer
        Data preprocessing pipeline.

    Returns
    -------
    Pipeline
        Full machine learning pipeline.
    """

    # TODO:
    # 1. Create Random Forest model
    # 2. Combine preprocessing + model
    # 3. Return pipeline

    pass


# =========================================================
# STEP 7 - TRAIN MODEL
# =========================================================

def train_model(
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series
) -> Pipeline:
    """
    Train machine learning model.

    Parameters
    ----------
    model : Pipeline
        Machine learning pipeline.

    X_train : pd.DataFrame
        Training features.

    y_train : pd.Series
        Training labels.

    Returns
    -------
    Pipeline
        Trained model.
    """

    # TODO:
    # 1. Fit model
    # 2. Return trained model

    pass


# =========================================================
# STEP 8 - MAKE PREDICTIONS
# =========================================================

def make_predictions(
    model: Pipeline,
    X_test: pd.DataFrame
) -> Tuple[pd.Series, pd.Series]:
    """
    Generate predictions and probabilities.

    Parameters
    ----------
    model : Pipeline
        Trained machine learning model.

    X_test : pd.DataFrame
        Test features.

    Returns
    -------
    Tuple[pd.Series, pd.Series]
        y_pred : Predicted labels
        y_prob : Prediction probabilities
    """

    # TODO:
    # 1. Predict class labels
    # 2. Predict probabilities
    # 3. Return both outputs

    pass


# =========================================================
# STEP 9 - EVALUATE MODEL
# =========================================================

def evaluate_model(
    y_test: pd.Series,
    y_pred: pd.Series,
    y_prob: pd.Series
) -> None:
    """
    Evaluate classification performance.

    Parameters
    ----------
    y_test : pd.Series
        True labels.

    y_pred : pd.Series
        Predicted labels.

    y_prob : pd.Series
        Predicted probabilities.

    Returns
    -------
    None
    """

    # TODO:
    # 1. Compute evaluation metrics
    # 2. Print model performance

    pass


# =========================================================
# STEP 10 - CONFUSION MATRIX
# =========================================================

def display_confusion_matrix(
    y_test: pd.Series,
    y_pred: pd.Series
) -> None:
    """
    Display confusion matrix.

    Parameters
    ----------
    y_test : pd.Series
        True labels.

    y_pred : pd.Series
        Predicted labels.

    Returns
    -------
    None
    """

    # TODO:
    # 1. Compute confusion matrix
    # 2. Display results

    pass


# =========================================================
# STEP 11 - FEATURE IMPORTANCE
# =========================================================

def feature_importance_analysis(
    model: Pipeline,
    numeric_cols: List[str],
    categorical_cols: List[str]
) -> pd.DataFrame:
    """
    Analyze feature importance.

    Parameters
    ----------
    model : Pipeline
        Trained machine learning pipeline.

    numeric_cols : List[str]
        Numerical feature names.

    categorical_cols : List[str]
        Categorical feature names.

    Returns
    -------
    pd.DataFrame
        DataFrame containing feature importances.
    """

    # TODO:
    # 1. Extract feature names
    # 2. Extract feature importance values
    # 3. Create importance DataFrame
    # 4. Plot top features
    # 5. Return DataFrame

    pass


# =========================================================
# STEP 12 - SAVE PREDICTIONS
# =========================================================

def save_predictions(
    test_df: pd.DataFrame,
    y_pred: pd.Series,
    y_prob: pd.Series,
    output_file: str
) -> None:
    """
    Save prediction results to CSV file.

    Parameters
    ----------
    test_df : pd.DataFrame
        Original test dataset.

    y_pred : pd.Series
        Predicted labels.

    y_prob : pd.Series
        Prediction probabilities.

    output_file : str
        Output CSV filename.

    Returns
    -------
    None
    """

    # TODO:
    # 1. Create output DataFrame
    # 2. Add predictions
    # 3. Save to CSV file

    pass


if __name__ == "__main__":

    # TODO:
    #Use this main function to run and test your functions
    pass
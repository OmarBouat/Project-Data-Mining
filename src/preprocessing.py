"""
Data preprocessing module.
Utilities for normalization, missing value handling, and outlier processing.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer


def detect_outliers_iqr(df, column, multiplier=1.5):
    """
    Detect outliers using the IQR (Interquartile Range) method.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    column : str
        Column name to analyze.
    multiplier : float
        IQR multiplier (default 1.5).
    
    Returns
    -------
    np.ndarray
        Outlier row indices.
    """
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)].index
    return outliers


def handle_zero_values(df, columns_to_check, fill_method='median'):
    """
    Treat zero values that should be considered missing.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    columns_to_check : list
        Columns where zeros are considered missing.
    fill_method : str
        Filling strategy ('mean', 'median', or 'drop').
    
    Returns
    -------
    pd.DataFrame
        Dataframe with processed zero values.
    """
    df_copy = df.copy()
    
    for col in columns_to_check:
        if col in df_copy.columns:
            df_copy.loc[df_copy[col] == 0, col] = np.nan
    
    if fill_method in ['mean', 'median']:
        imputer = SimpleImputer(strategy=fill_method)
        df_copy[columns_to_check] = imputer.fit_transform(df_copy[columns_to_check])
    elif fill_method == 'drop':
        df_copy = df_copy.dropna(subset=columns_to_check)
    
    return df_copy


def normalize_features(X, method='standard'):
    """
    Normalize feature values.
    
    Parameters
    ----------
    X : np.ndarray or pd.DataFrame
        Feature matrix to normalize.
    method : str
        Normalization method ('standard' or 'minmax').
    
    Returns
    -------
    np.ndarray
        Normalized feature matrix.
    scaler : sklearn scaler
        Fitted scaler for future transformations.
    """
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    else:
        raise ValueError("Method must be 'standard' or 'minmax'")
    
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def check_missing_values(df):
    """
    Return count and percentage of missing values per column.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe to inspect.
    
    Returns
    -------
    pd.DataFrame
        Missing-value report.
    """
    missing = pd.DataFrame({
        'Column': df.columns,
        'Missing': df.isnull().sum().values,
        'Percentage': (df.isnull().sum().values / len(df) * 100).round(2)
    })
    
    return missing[missing['Missing'] > 0]

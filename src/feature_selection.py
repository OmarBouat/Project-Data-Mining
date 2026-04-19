"""
Feature selection module.
Utilities to identify and select the most relevant variables.
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt


def feature_importance_univariate(X, y, k=None, score_func='f_classif'):
    """
    Univariate feature selection based on statistical scores.
    
    Parameters
    ----------
    X : np.ndarray or pd.DataFrame
        Feature matrix.
    y : np.ndarray
        Target vector.
    k : int, optional
        Number of features to select.
    score_func : str
        Scoring function ('f_classif' or 'mutual_info').
    
    Returns
    -------
    dict
        Dictionary with feature scores and selected indices.
    """
    if score_func == 'mutual_info':
        score_f = mutual_info_classif
    else:
        score_f = f_classif
    
    if k is None:
        k = X.shape[1]
    
    selector = SelectKBest(score_func=score_f, k=k)
    selector.fit(X, y)
    
    feature_scores = pd.DataFrame({
        'Feature': X.columns if isinstance(X, pd.DataFrame) else [f'Feature_{i}' for i in range(X.shape[1])],
        'Score': selector.scores_
    }).sort_values('Score', ascending=False)
    
    return {
        'scores': feature_scores,
        'selected_indices': selector.get_support(indices=True),
        'selector': selector
    }


def feature_importance_tree(X, y, n_estimators=100):
    """
    Tree-based feature importance from a Random Forest classifier.
    
    Parameters
    ----------
    X : np.ndarray or pd.DataFrame
        Feature matrix.
    y : np.ndarray
        Target vector.
    n_estimators : int
        Number of trees.
    
    Returns
    -------
    pd.DataFrame
        Sorted feature importances.
    """
    if isinstance(X, np.ndarray):
        X = pd.DataFrame(X, columns=[f'Feature_{i}' for i in range(X.shape[1])])
    
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    rf.fit(X, y)
    
    importances = pd.DataFrame({
        'Feature': X.columns,
        'Importance': rf.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    return importances


def correlation_analysis(X, y):
    """
    Correlation analysis between features and target.
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series or np.ndarray
        Target vector.
    
    Returns
    -------
    pd.DataFrame
        Correlations sorted by absolute value.
    """
    if isinstance(X, np.ndarray):
        X = pd.DataFrame(X)
    
    if isinstance(y, np.ndarray):
        y = pd.Series(y)
    
    X_with_target = X.copy()
    X_with_target['Target'] = y
    
    correlations = X_with_target.corr()['Target'].drop('Target').sort_values(ascending=False, key=abs)
    
    return pd.DataFrame({
        'Feature': correlations.index,
        'Correlation': correlations.values
    })


def select_top_features(feature_scores, k=None, threshold=None):
    """
    Select top-k features or those above a score threshold.
    
    Parameters
    ----------
    feature_scores : pd.DataFrame
        DataFrame with 'Feature' and 'Score'.
    k : int, optional
        Number of features to select.
    threshold : float, optional
        Minimum score threshold.
    
    Returns
    -------
    list
        Selected feature names.
    """
    if k is not None:
        return feature_scores.head(k)['Feature'].tolist()
    elif threshold is not None:
        return feature_scores[feature_scores['Score'] >= threshold]['Feature'].tolist()
    else:
        return feature_scores['Feature'].tolist()

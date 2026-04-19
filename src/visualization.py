"""
Visualization module.
Functions for creating professional data and model result plots.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report
import warnings
warnings.filterwarnings('ignore')


def set_style(style='whitegrid', palette='husl'):
    """Set global plotting style."""
    sns.set_style(style)
    sns.set_palette(palette)
    plt.rcParams['figure.figsize'] = (12, 6)
    plt.rcParams['font.size'] = 10


def plot_missing_values(df):
    """Plot missing value counts."""
    plt.figure(figsize=(10, 5))
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    
    if len(missing) > 0:
        missing.plot(kind='barh', color='coral')
        plt.xlabel('Number of missing values')
        plt.title('Missing Values by Column')
        plt.tight_layout()
    else:
        plt.text(0.5, 0.5, 'No missing values', 
                ha='center', va='center', transform=plt.gca().transAxes)
    
    return plt.gcf()


def plot_distributions(df, columns, target=None):
    """Plot feature distributions."""
    n_cols = len(columns)
    n_rows = (n_cols + 2) // 3
    
    fig, axes = plt.subplots(n_rows, 3, figsize=(15, 4*n_rows))
    axes = axes.flatten()

    use_target_hue = False
    if target is not None and target in df.columns:
        use_target_hue = df[target].nunique() <= 8
    
    for idx, col in enumerate(columns):
        if use_target_hue:
            sns.histplot(data=df, x=col, hue=target, kde=True, ax=axes[idx])
        else:
            sns.histplot(data=df, x=col, kde=True, ax=axes[idx], color='skyblue', bins=30)
        axes[idx].set_title(f'Distribution of {col}')
        axes[idx].set_xlabel(col)
        axes[idx].set_ylabel('Count')
    
    for idx in range(len(columns), len(axes)):
        fig.delaxes(axes[idx])
    
    plt.tight_layout()
    return fig


def plot_boxplots(df, columns, target=None):
    """Plot boxplots for outlier inspection."""
    n_cols = len(columns)
    n_rows = (n_cols + 2) // 3
    
    fig, axes = plt.subplots(n_rows, 3, figsize=(15, 4*n_rows))
    axes = axes.flatten()

    use_target_axis = False
    if target is not None and target in df.columns:
        use_target_axis = df[target].nunique() <= 8
    
    for idx, col in enumerate(columns):
        if use_target_axis:
            sns.boxplot(data=df, x=target, y=col, ax=axes[idx])
        else:
            sns.boxplot(data=df, x=col, ax=axes[idx], color='salmon')
        axes[idx].set_title(f'Boxplot - {col}')
        if use_target_axis:
            axes[idx].tick_params(axis='x', rotation=90)
        else:
            axes[idx].set_xlabel(col)
            axes[idx].set_ylabel('Value')
    
    for idx in range(len(columns), len(axes)):
        fig.delaxes(axes[idx])
    
    plt.tight_layout()
    return fig


def plot_correlation_heatmap(df, figsize=(10, 8)):
    """Plot a correlation heatmap."""
    fig, ax = plt.subplots(figsize=figsize)
    
    # Keep only numeric columns
    numeric_df = df.select_dtypes(include=[np.number])
    
    correlation_matrix = numeric_df.corr()
    
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
    
    plt.title('Correlation Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return fig


def plot_feature_importance(feature_scores, top_k=10, title='Feature Importance'):
    """Plot feature importance scores."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    top_features = feature_scores.head(top_k)

    # Support outputs from different feature selection methods
    if 'Score' in top_features.columns:
        score_col = 'Score'
    elif 'Importance' in top_features.columns:
        score_col = 'Importance'
    else:
        raise ValueError("feature_scores must contain either 'Score' or 'Importance' column")

    sns.barplot(data=top_features, x=score_col, y='Feature', ax=ax, palette='viridis')
    ax.set_xlabel('Importance Score', fontsize=12)
    ax.set_ylabel('Features', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    return fig


def plot_confusion_matrix(y_true, y_pred, model_name='Model', labels=None):
    """Plot the confusion matrix."""
    if labels is None:
        labels = np.unique(np.concatenate([np.asarray(y_true), np.asarray(y_pred)]))

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, 
                cbar_kws={'label': 'Count'}, 
                xticklabels=labels,
                yticklabels=labels)
    
    ax.set_xlabel('Prediction', fontsize=12)
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    return fig


def plot_roc_curve(y_true, y_pred_proba, model_name='Model'):
    """Plot ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Chance')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(f'ROC Curve - {model_name}', fontsize=14, fontweight='bold')
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_metrics_comparison(results_df):
    """Plot metric comparison across models."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    x = np.arange(len(results_df))
    width = 0.2
    
    for i, metric in enumerate(metrics):
        if metric in results_df.columns:
            ax.bar(x + i*width, results_df[metric], width, label=metric)
    
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Performance Metric Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(results_df['Model'])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    return fig

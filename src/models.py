"""
Model training and evaluation module.
Includes optimization and performance reporting for classification models.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, classification_report)
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    """Class to train, optimize, and evaluate models."""
    
    def __init__(self, cv=4, random_state=42):
        """
        Initialize the model evaluator.
        
        Parameters
        ----------
        cv : int
            Number of cross-validation folds.
        random_state : int
            Random seed for reproducibility.
        """
        self.cv = cv
        self.random_state = random_state
        self.models = {}
        self.results = []
    
    def add_logistic_regression(self, name='Logistic Regression'):
        """Add Logistic Regression with an optimization grid."""
        param_grid = {
            'C': [0.1, 1, 10],
            'penalty': ['l2'],
            'solver': ['lbfgs']
        }
        
        model = LogisticRegression(max_iter=1000, random_state=self.random_state)
        
        self.models[name] = {
            'model': model,
            'params': param_grid,
            'type': 'LogisticRegression'
        }
    
    def add_random_forest(self, name='Random Forest'):
        """Add Random Forest with an optimization grid."""
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [None, 15],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }
        
        model = RandomForestClassifier(random_state=self.random_state)
        
        self.models[name] = {
            'model': model,
            'params': param_grid,
            'type': 'RandomForest'
        }
    
    def add_svc(self, name='SVM'):
        """Add Support Vector Machine with an optimization grid."""
        param_grid = {
            'C': [1, 10],
            'kernel': ['linear', 'rbf'],
            'gamma': ['scale']
        }
        
        model = SVC(probability=True, random_state=self.random_state)
        
        self.models[name] = {
            'model': model,
            'params': param_grid,
            'type': 'SVM'
        }
    
    def add_gradient_boosting(self, name='Gradient Boosting'):
        """Add Gradient Boosting with an optimization grid."""
        param_grid = {
            'n_estimators': [100, 150],
            'learning_rate': [0.05, 0.1],
            'max_depth': [3, 5],
            'min_samples_split': [2, 5]
        }
        
        model = GradientBoostingClassifier(random_state=self.random_state)
        
        self.models[name] = {
            'model': model,
            'params': param_grid,
            'type': 'GradientBoosting'
        }
    
    def optimize_model(self, X_train, y_train, model_name):
        """
        Optimize a model's hyperparameters with GridSearchCV.
        
        Parameters
        ----------
        X_train : np.ndarray
            Training features.
        y_train : np.ndarray
            Training labels.
        model_name : str
            Model name to optimize.
        
        Returns
        -------
        GridSearchCV
            Fitted GridSearchCV object.
        """
        model_info = self.models[model_name]
        
        grid_search = GridSearchCV(
            estimator=model_info['model'],
            param_grid=model_info['params'],
            cv=self.cv,
            scoring='accuracy',
            n_jobs=-1,
            verbose=0
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"✓ {model_name} optimized")
        print(f"  Best parameters: {grid_search.best_params_}")
        print(f"  Best CV score: {grid_search.best_score_:.4f}")
        print()
        
        return grid_search
    
    def evaluate_model(self, model, X_test, y_test, model_name='Model'):
        """
        Evaluate a trained model.
        
        Parameters
        ----------
        model : estimator
            Trained model.
        X_test : np.ndarray
            Test features.
        y_test : np.ndarray
            Test labels.
        model_name : str
            Model display name.
        
        Returns
        -------
        dict
            Dictionary with performance metrics.
        """
        y_pred = model.predict(X_test)
        classes = np.unique(y_test)
        average_mode = 'binary' if len(classes) == 2 else 'weighted'
        
        # Models that support probability estimates
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X_test)
            if len(classes) == 2:
                roc_auc = roc_auc_score(y_test, y_pred_proba[:, 1])
            else:
                roc_auc = roc_auc_score(y_test, y_pred_proba, multi_class='ovr', average='weighted')
        else:
            roc_auc = None
        
        metrics = {
            'Model': model_name,
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred, average=average_mode, zero_division=0),
            'Recall': recall_score(y_test, y_pred, average=average_mode, zero_division=0),
            'F1-Score': f1_score(y_test, y_pred, average=average_mode, zero_division=0),
            'ROC-AUC': roc_auc,
            'Predictions': y_pred,
            'Proba': y_pred_proba if roc_auc is not None else None
        }
        
        return metrics
    
    def get_results_dataframe(self):
        """Return accumulated results as a DataFrame."""
        df_results = pd.DataFrame(self.results)
        return df_results[['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']]

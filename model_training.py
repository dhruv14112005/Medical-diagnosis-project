"""
Model Training Module
--------------------
This module handles training multiple machine learning models
and comparing their performance.

Models Included:
1. Logistic Regression - Simple, interpretable, good baseline
2. Decision Tree - Easy to understand, captures non-linear patterns
3. Random Forest - Ensemble of trees, usually better than single tree
4. Support Vector Machine (SVM) - Effective in high-dimensional spaces
5. K-Nearest Neighbors (KNN) - Instance-based learning
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
import joblib
import os
import warnings

warnings.filterwarnings('ignore')


class ModelTrainer:
    """
    Class to train, evaluate, and compare multiple ML models.
    
    Attributes:
    -----------
    models : dict
        Dictionary of model names and their instances
    results : dict
        Dictionary storing training results for each model
    best_model : tuple
        (model_name, model_instance) of the best performing model
    """
    
    def __init__(self):
        """Initialize the ModelTrainer with default models."""
        self.models = self._get_default_models()
        self.results = {}
        self.best_model = None
        
    def _get_default_models(self) -> dict:
        """
        Define the default models with their configurations.
        
        Each model is configured with reasonable hyperparameters for
        the diabetes prediction task.
        
        Returns:
        --------
        dict
            Dictionary of model names and instances
        """
        models = {
            'Logistic Regression': LogisticRegression(
                max_iter=1000,           # Enough iterations to converge
                random_state=42,
                class_weight='balanced'  # Handle class imbalance
            ),
            
            'Decision Tree': DecisionTreeClassifier(
                max_depth=5,             # Prevent overfitting
                min_samples_split=10,    # Minimum samples to split a node
                min_samples_leaf=5,      # Minimum samples in leaf node
                random_state=42,
                class_weight='balanced'
            ),
            
            'Random Forest': RandomForestClassifier(
                n_estimators=100,        # Number of trees
                max_depth=10,            # Maximum depth of trees
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1,               # Use all CPU cores
                class_weight='balanced'
            ),
            
            'Support Vector Machine': SVC(
                kernel='rbf',            # Radial Basis Function kernel
                C=1.0,                   # Regularization parameter
                gamma='scale',           # Kernel coefficient
                probability=True,        # Enable probability estimates
                random_state=42,
                class_weight='balanced'
            ),
            
            'K-Nearest Neighbors': KNeighborsClassifier(
                n_neighbors=5,           # Number of neighbors
                weights='distance',      # Weight by distance
                metric='minkowski',      # Distance metric
                p=2                      # Euclidean distance
            )
        }
        
        return models
    
    def train_single_model(self, model_name: str, X_train: pd.DataFrame, 
                           y_train: pd.Series, X_test: pd.DataFrame, 
                           y_test: pd.Series) -> dict:
        """
        Train a single model and return its performance metrics.
        
        Parameters:
        -----------
        model_name : str
            Name of the model to train
        X_train, X_test : pd.DataFrame
            Training and testing features
        y_train, y_test : pd.Series
            Training and testing targets
            
        Returns:
        --------
        dict
            Dictionary containing model and performance metrics
        """
        model = self.models[model_name]
        
        # Train the model
        model.fit(X_train, y_train)
        
        # Get predictions
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        
        # Get prediction probabilities if available
        if hasattr(model, 'predict_proba'):
            train_proba = model.predict_proba(X_train)[:, 1]
            test_proba = model.predict_proba(X_test)[:, 1]
        else:
            train_proba = None
            test_proba = None
        
        # Cross-validation score (5-fold)
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        
        return {
            'model': model,
            'train_pred': train_pred,
            'test_pred': test_pred,
            'train_proba': train_proba,
            'test_proba': test_proba,
            'cv_scores': cv_scores,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std()
        }
    
    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                         X_test: pd.DataFrame, y_test: pd.Series) -> dict:
        """
        Train all models and store results.
        
        Parameters:
        -----------
        X_train, X_test : pd.DataFrame
            Training and testing features
        y_train, y_test : pd.Series
            Training and testing targets
            
        Returns:
        --------
        dict
            Dictionary containing results for all models
        """
        print("\n" + "="*50)
        print("MODEL TRAINING")
        print("="*50)
        
        for model_name in self.models:
            print(f"\n  Training {model_name}...")
            self.results[model_name] = self.train_single_model(
                model_name, X_train, y_train, X_test, y_test
            )
            print(f"    ✓ Cross-validation accuracy: {self.results[model_name]['cv_mean']:.4f} "
                  f"(±{self.results[model_name]['cv_std']:.4f})")
        
        print("\n" + "="*50)
        print("TRAINING COMPLETE")
        print("="*50)
        
        return self.results
    
    def hyperparameter_tuning(self, model_name: str, param_grid: dict,
                              X_train: pd.DataFrame, y_train: pd.Series,
                              cv: int = 5) -> dict:
        """
        Perform hyperparameter tuning using GridSearchCV.
        
        GridSearchCV exhaustively searches through the parameter grid
        and finds the best combination using cross-validation.
        
        Parameters:
        -----------
        model_name : str
            Name of the model to tune
        param_grid : dict
            Dictionary of parameters and their values to try
        X_train : pd.DataFrame
            Training features
        y_train : pd.Series
            Training targets
        cv : int
            Number of cross-validation folds
            
        Returns:
        --------
        dict
            Best parameters and score
        """
        print(f"\n  Tuning {model_name}...")
        
        model = self.models[model_name]
        
        grid_search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            cv=cv,
            scoring='accuracy',
            n_jobs=-1,
            verbose=0
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"    Best parameters: {grid_search.best_params_}")
        print(f"    Best CV score: {grid_search.best_score_:.4f}")
        
        # Update the model with best parameters
        self.models[model_name] = grid_search.best_estimator_
        
        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'best_estimator': grid_search.best_estimator_
        }
    
    def get_best_model(self, metric: str = 'cv_mean') -> tuple:
        """
        Get the best performing model based on specified metric.
        
        Parameters:
        -----------
        metric : str
            Metric to use for comparison (default: cross-validation mean accuracy)
            
        Returns:
        --------
        tuple
            (model_name, model_instance, score)
        """
        if not self.results:
            raise ValueError("No models trained yet. Call train_all_models first.")
        
        best_name = max(self.results, key=lambda x: self.results[x][metric])
        best_score = self.results[best_name][metric]
        best_model = self.results[best_name]['model']
        
        self.best_model = (best_name, best_model, best_score)
        
        print(f"\n  Best Model: {best_name}")
        print(f"  CV Accuracy: {best_score:.4f}")
        
        return self.best_model
    
    def save_model(self, model, filepath: str) -> None:
        """
        Save a trained model to disk using joblib.
        
        Parameters:
        -----------
        model : sklearn estimator
            Trained model to save
        filepath : str
            Path to save the model
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(model, filepath)
        print(f"  Model saved to: {filepath}")
    
    def load_model(self, filepath: str):
        """
        Load a saved model from disk.
        
        Parameters:
        -----------
        filepath : str
            Path to the saved model
            
        Returns:
        --------
        sklearn estimator
            Loaded model
        """
        model = joblib.load(filepath)
        print(f"  Model loaded from: {filepath}")
        return model


def get_hyperparameter_grids() -> dict:
    """
    Return default hyperparameter grids for tuning.
    
    Returns:
    --------
    dict
        Dictionary of model names and their parameter grids
    """
    return {
        'Logistic Regression': {
            'C': [0.01, 0.1, 1, 10],
            'solver': ['lbfgs', 'liblinear']
        },
        
        'Decision Tree': {
            'max_depth': [3, 5, 7, 10],
            'min_samples_split': [5, 10, 20],
            'min_samples_leaf': [2, 5, 10]
        },
        
        'Random Forest': {
            'n_estimators': [50, 100, 200],
            'max_depth': [5, 10, 15],
            'min_samples_split': [5, 10]
        },
        
        'Support Vector Machine': {
            'C': [0.1, 1, 10],
            'kernel': ['rbf', 'linear'],
            'gamma': ['scale', 'auto']
        },
        
        'K-Nearest Neighbors': {
            'n_neighbors': [3, 5, 7, 9],
            'weights': ['uniform', 'distance'],
            'p': [1, 2]
        }
    }


def plot_cv_comparison(results: dict, save_path: str = None) -> None:
    """
    Plot cross-validation scores comparison for all models.
    
    Parameters:
    -----------
    results : dict
        Dictionary containing training results
    save_path : str, optional
        Path to save the figure
    """
    models = list(results.keys())
    cv_means = [results[m]['cv_mean'] for m in models]
    cv_stds = [results[m]['cv_std'] for m in models]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(models))
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(models)))
    
    bars = ax.bar(x, cv_means, yerr=cv_stds, capsize=5, color=colors, 
                  edgecolor='black', linewidth=1.5)
    
    # Add value labels
    for bar, mean, std in zip(bars, cv_means, cv_stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.01,
                f'{mean:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('Cross-Validation Accuracy', fontsize=12)
    ax.set_title('Model Comparison: Cross-Validation Accuracy', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha='right')
    ax.set_ylim(0, 1.1)
    
    # Add horizontal line at best score
    ax.axhline(y=max(cv_means), color='red', linestyle='--', alpha=0.7, 
               label=f'Best: {max(cv_means):.3f}')
    ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.show()


# Quick test when running this file directly
if __name__ == "__main__":
    from data_loader import load_diabetes_dataset
    from preprocessing import preprocess_pipeline
    
    # Load and preprocess data
    df = load_diabetes_dataset()
    X_train, X_test, y_train, y_test, scaler = preprocess_pipeline(df)
    
    # Train models
    trainer = ModelTrainer()
    results = trainer.train_all_models(X_train, y_train, X_test, y_test)
    
    # Get best model
    best_name, best_model, best_score = trainer.get_best_model()
    
    # Save best model
    trainer.save_model(best_model, 'models/best_model.pkl')
    
    # Plot comparison
    plot_cv_comparison(results, 'plots/cv_comparison.png')

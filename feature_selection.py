"""
Feature Selection Module
------------------------
This module provides methods to identify the most important features
for predicting diabetes.

Why Feature Selection Matters:
- Reduces model complexity
- Improves training speed
- Can improve model accuracy by removing noise
- Makes the model more interpretable
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_selection import (
    SelectKBest, 
    f_classif, 
    mutual_info_classif,
    RFE
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import warnings

warnings.filterwarnings('ignore')


def univariate_selection(X: pd.DataFrame, y: pd.Series, k: int = 'all') -> pd.DataFrame:
    """
    Perform univariate feature selection using ANOVA F-test.
    
    ANOVA F-test measures whether the mean of a feature differs
    significantly between classes. Higher scores = more important features.
    
    Parameters:
    -----------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target variable
    k : int or 'all'
        Number of top features to select
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with feature scores and rankings
    """
    # Apply SelectKBest with ANOVA F-test
    selector = SelectKBest(score_func=f_classif, k=k if k != 'all' else X.shape[1])
    selector.fit(X, y)
    
    # Create results dataframe
    scores = pd.DataFrame({
        'Feature': X.columns,
        'F_Score': selector.scores_,
        'P_Value': selector.pvalues_
    })
    
    scores = scores.sort_values('F_Score', ascending=False).reset_index(drop=True)
    scores['Rank'] = range(1, len(scores) + 1)
    
    return scores


def mutual_information_selection(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """
    Feature selection using Mutual Information.
    
    Mutual Information measures the amount of information that knowing
    one variable provides about another. Unlike correlation, it can
    capture non-linear relationships.
    
    Parameters:
    -----------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target variable
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with MI scores
    """
    # Calculate mutual information scores
    mi_scores = mutual_info_classif(X, y, random_state=42)
    
    # Create results dataframe
    scores = pd.DataFrame({
        'Feature': X.columns,
        'MI_Score': mi_scores
    })
    
    scores = scores.sort_values('MI_Score', ascending=False).reset_index(drop=True)
    scores['Rank'] = range(1, len(scores) + 1)
    
    return scores


def random_forest_importance(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """
    Feature importance from Random Forest classifier.
    
    Random Forest calculates feature importance based on how much
    each feature contributes to reducing impurity (Gini) across all trees.
    
    Advantages:
    - Captures non-linear relationships
    - Handles feature interactions
    - Robust to outliers
    
    Parameters:
    -----------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target variable
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with importance scores
    """
    # Train Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    
    # Get feature importances
    importances = rf.feature_importances_
    
    # Create results dataframe
    scores = pd.DataFrame({
        'Feature': X.columns,
        'RF_Importance': importances
    })
    
    scores = scores.sort_values('RF_Importance', ascending=False).reset_index(drop=True)
    scores['Rank'] = range(1, len(scores) + 1)
    
    return scores


def recursive_feature_elimination(X: pd.DataFrame, y: pd.Series, 
                                   n_features: int = 5) -> pd.DataFrame:
    """
    Recursive Feature Elimination (RFE).
    
    RFE works by:
    1. Training a model with all features
    2. Ranking features by importance
    3. Removing the least important feature
    4. Repeating until desired number of features reached
    
    Parameters:
    -----------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target variable
    n_features : int
        Number of features to select
        
    Returns:
    --------
    pd.DataFrame
        DataFrame showing which features were selected
    """
    # Use Logistic Regression as the base estimator
    estimator = LogisticRegression(max_iter=1000, random_state=42)
    
    # Perform RFE
    rfe = RFE(estimator=estimator, n_features_to_select=n_features)
    rfe.fit(X, y)
    
    # Create results dataframe
    scores = pd.DataFrame({
        'Feature': X.columns,
        'Selected': rfe.support_,
        'Ranking': rfe.ranking_
    })
    
    scores = scores.sort_values('Ranking').reset_index(drop=True)
    
    return scores


def plot_feature_importance_comparison(X: pd.DataFrame, y: pd.Series, 
                                       save_path: str = None) -> pd.DataFrame:
    """
    Compare feature importance across multiple methods.
    
    Combines results from different selection methods to provide
    a robust ranking of feature importance.
    
    Parameters:
    -----------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target variable
    save_path : str, optional
        Path to save the figure
        
    Returns:
    --------
    pd.DataFrame
        Combined importance scores from all methods
    """
    print("  Computing ANOVA F-test scores...")
    f_scores = univariate_selection(X, y)
    
    print("  Computing Mutual Information scores...")
    mi_scores = mutual_information_selection(X, y)
    
    print("  Computing Random Forest importance...")
    rf_scores = random_forest_importance(X, y)
    
    # Normalize scores to 0-1 range for comparison
    def normalize(series):
        return (series - series.min()) / (series.max() - series.min())
    
    # Combine all scores
    combined = pd.DataFrame({'Feature': X.columns})
    combined = combined.merge(f_scores[['Feature', 'F_Score']], on='Feature')
    combined = combined.merge(mi_scores[['Feature', 'MI_Score']], on='Feature')
    combined = combined.merge(rf_scores[['Feature', 'RF_Importance']], on='Feature')
    
    # Normalize scores
    combined['F_Score_Norm'] = normalize(combined['F_Score'])
    combined['MI_Score_Norm'] = normalize(combined['MI_Score'])
    combined['RF_Importance_Norm'] = normalize(combined['RF_Importance'])
    
    # Calculate average importance
    combined['Avg_Importance'] = (
        combined['F_Score_Norm'] + 
        combined['MI_Score_Norm'] + 
        combined['RF_Importance_Norm']
    ) / 3
    
    combined = combined.sort_values('Avg_Importance', ascending=False).reset_index(drop=True)
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Plot 1: ANOVA F-Score
    ax1 = axes[0, 0]
    sorted_f = combined.sort_values('F_Score', ascending=True)
    ax1.barh(sorted_f['Feature'], sorted_f['F_Score'], color='steelblue', edgecolor='black')
    ax1.set_xlabel('F-Score', fontsize=11)
    ax1.set_title('ANOVA F-test Scores', fontsize=13, fontweight='bold')
    
    # Plot 2: Mutual Information
    ax2 = axes[0, 1]
    sorted_mi = combined.sort_values('MI_Score', ascending=True)
    ax2.barh(sorted_mi['Feature'], sorted_mi['MI_Score'], color='coral', edgecolor='black')
    ax2.set_xlabel('MI Score', fontsize=11)
    ax2.set_title('Mutual Information Scores', fontsize=13, fontweight='bold')
    
    # Plot 3: Random Forest Importance
    ax3 = axes[1, 0]
    sorted_rf = combined.sort_values('RF_Importance', ascending=True)
    ax3.barh(sorted_rf['Feature'], sorted_rf['RF_Importance'], color='mediumseagreen', edgecolor='black')
    ax3.set_xlabel('Importance', fontsize=11)
    ax3.set_title('Random Forest Feature Importance', fontsize=13, fontweight='bold')
    
    # Plot 4: Combined Average
    ax4 = axes[1, 1]
    sorted_avg = combined.sort_values('Avg_Importance', ascending=True)
    colors = plt.cm.RdYlGn(sorted_avg['Avg_Importance'])
    ax4.barh(sorted_avg['Feature'], sorted_avg['Avg_Importance'], color=colors, edgecolor='black')
    ax4.set_xlabel('Average Importance (Normalized)', fontsize=11)
    ax4.set_title('Combined Feature Importance', fontsize=13, fontweight='bold')
    
    plt.suptitle('Feature Importance Analysis', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.show()
    
    return combined


def get_top_features(X: pd.DataFrame, y: pd.Series, n_features: int = 5) -> list:
    """
    Get the top N most important features.
    
    Parameters:
    -----------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target variable
    n_features : int
        Number of top features to return
        
    Returns:
    --------
    list
        Names of top features
    """
    importance_df = plot_feature_importance_comparison(X, y)
    top_features = importance_df.head(n_features)['Feature'].tolist()
    
    print(f"\n  Top {n_features} Features: {top_features}")
    
    return top_features


def run_feature_selection(X: pd.DataFrame, y: pd.Series, 
                          output_dir: str = 'plots') -> pd.DataFrame:
    """
    Run complete feature selection analysis.
    
    Parameters:
    -----------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target variable
    output_dir : str
        Directory to save plots
        
    Returns:
    --------
    pd.DataFrame
        Feature importance rankings
    """
    print("\n" + "="*50)
    print("FEATURE SELECTION ANALYSIS")
    print("="*50)
    
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n1. Computing feature importance using multiple methods...")
    importance_df = plot_feature_importance_comparison(
        X, y, 
        save_path=f'{output_dir}/feature_importance.png'
    )
    
    print("\n2. Feature Importance Rankings (Combined):")
    print(importance_df[['Feature', 'Avg_Importance']].to_string(index=False))
    
    print("\n3. Performing Recursive Feature Elimination...")
    rfe_results = recursive_feature_elimination(X, y, n_features=5)
    print("   Selected features:", rfe_results[rfe_results['Selected']]['Feature'].tolist())
    
    print("\n" + "="*50)
    print("FEATURE SELECTION COMPLETE")
    print("="*50)
    
    return importance_df


# Quick test when running this file directly
if __name__ == "__main__":
    from data_loader import load_diabetes_dataset
    from preprocessing import preprocess_pipeline
    
    df = load_diabetes_dataset()
    X_train, X_test, y_train, y_test, scaler = preprocess_pipeline(df)
    
    importance_df = run_feature_selection(X_train, y_train)

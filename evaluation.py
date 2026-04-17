"""
Model Evaluation Module
-----------------------
This module provides comprehensive model evaluation metrics and visualizations.

Metrics Explained:
- Accuracy: Overall correctness (correct predictions / total predictions)
- Precision: Of predicted positives, how many are actually positive?
- Recall: Of actual positives, how many did we predict correctly?
- F1 Score: Harmonic mean of precision and recall
- AUC-ROC: Area Under the Receiver Operating Characteristic curve
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)
import os


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                      y_proba: np.ndarray = None) -> dict:
    """
    Calculate all evaluation metrics for a model.
    
    Parameters:
    -----------
    y_true : np.ndarray
        True labels
    y_pred : np.ndarray
        Predicted labels
    y_proba : np.ndarray, optional
        Predicted probabilities for positive class
        
    Returns:
    --------
    dict
        Dictionary containing all metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0),
        'confusion_matrix': confusion_matrix(y_true, y_pred)
    }
    
    if y_proba is not None:
        metrics['auc_roc'] = roc_auc_score(y_true, y_proba)
        metrics['avg_precision'] = average_precision_score(y_true, y_proba)
    
    return metrics


def print_classification_report(y_true: np.ndarray, y_pred: np.ndarray, 
                                model_name: str = "Model") -> None:
    """
    Print detailed classification report.
    
    Parameters:
    -----------
    y_true : np.ndarray
        True labels
    y_pred : np.ndarray
        Predicted labels
    model_name : str
        Name of the model for display
    """
    print(f"\n{'='*50}")
    print(f"Classification Report: {model_name}")
    print('='*50)
    print("\nClass Labels:")
    print("  0 = No Diabetes")
    print("  1 = Diabetes")
    print("\n" + classification_report(y_true, y_pred, 
                                       target_names=['No Diabetes', 'Diabetes']))


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                          model_name: str = "Model", save_path: str = None) -> None:
    """
    Plot confusion matrix as a heatmap.
    
    The confusion matrix shows:
    - True Negatives (TN): Correctly predicted no diabetes
    - False Positives (FP): Incorrectly predicted diabetes (Type I error)
    - False Negatives (FN): Incorrectly predicted no diabetes (Type II error)
    - True Positives (TP): Correctly predicted diabetes
    
    Parameters:
    -----------
    y_true : np.ndarray
        True labels
    y_pred : np.ndarray
        Predicted labels
    model_name : str
        Name of the model for title
    save_path : str, optional
        Path to save the figure
    """
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Diabetes', 'Diabetes'],
                yticklabels=['No Diabetes', 'Diabetes'],
                annot_kws={'fontsize': 16},
                cbar_kws={'label': 'Count'})
    
    plt.ylabel('Actual', fontsize=12)
    plt.xlabel('Predicted', fontsize=12)
    plt.title(f'Confusion Matrix: {model_name}', fontsize=14, fontweight='bold')
    
    # Add explanation text
    tn, fp, fn, tp = cm.ravel()
    text = f"TN={tn} | FP={fp}\nFN={fn} | TP={tp}"
    plt.figtext(0.02, 0.02, f"Correct: {tn+tp} | Incorrect: {fp+fn}", fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.show()


def plot_roc_curve(y_true: np.ndarray, y_proba: np.ndarray,
                   model_name: str = "Model", save_path: str = None) -> None:
    """
    Plot ROC (Receiver Operating Characteristic) curve.
    
    ROC curve shows the trade-off between:
    - True Positive Rate (Sensitivity/Recall)
    - False Positive Rate (1 - Specificity)
    
    A perfect model has AUC = 1, random guessing has AUC = 0.5
    
    Parameters:
    -----------
    y_true : np.ndarray
        True labels
    y_proba : np.ndarray
        Predicted probabilities
    model_name : str
        Name of the model for title
    save_path : str, optional
        Path to save the figure
    """
    if y_proba is None:
        print("  Warning: No probability predictions available for ROC curve")
        return
    
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Plot ROC curve
    ax.plot(fpr, tpr, color='darkorange', lw=2, 
            label=f'ROC curve (AUC = {auc:.3f})')
    
    # Plot diagonal (random classifier)
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
            label='Random Classifier (AUC = 0.5)')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(f'ROC Curve: {model_name}', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    # Add optimal threshold point
    optimal_idx = np.argmax(tpr - fpr)
    ax.scatter(fpr[optimal_idx], tpr[optimal_idx], marker='o', color='red', s=100,
               label=f'Optimal threshold: {thresholds[optimal_idx]:.3f}')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.show()


def plot_precision_recall_curve(y_true: np.ndarray, y_proba: np.ndarray,
                                 model_name: str = "Model", save_path: str = None) -> None:
    """
    Plot Precision-Recall curve.
    
    Precision-Recall curve is especially useful for imbalanced datasets.
    It shows the trade-off between:
    - Precision: How many selected items are relevant?
    - Recall: How many relevant items are selected?
    
    Parameters:
    -----------
    y_true : np.ndarray
        True labels
    y_proba : np.ndarray
        Predicted probabilities
    model_name : str
        Name of the model for title
    save_path : str, optional
        Path to save the figure
    """
    if y_proba is None:
        print("  Warning: No probability predictions available for PR curve")
        return
    
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    avg_precision = average_precision_score(y_true, y_proba)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.plot(recall, precision, color='blue', lw=2,
            label=f'PR curve (AP = {avg_precision:.3f})')
    
    # Add baseline (random classifier)
    baseline = y_true.mean()
    ax.axhline(y=baseline, color='red', linestyle='--', 
               label=f'Baseline (P={baseline:.3f})')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title(f'Precision-Recall Curve: {model_name}', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.show()


def compare_models_evaluation(results: dict, y_test: np.ndarray,
                               save_path: str = None) -> pd.DataFrame:
    """
    Create comparison table of all models' evaluation metrics.
    
    Parameters:
    -----------
    results : dict
        Dictionary containing training results for all models
    y_test : np.ndarray
        True test labels
    save_path : str, optional
        Path to save the metrics table as CSV
        
    Returns:
    --------
    pd.DataFrame
        Comparison table of all metrics
    """
    comparison_data = []
    
    for model_name, result in results.items():
        metrics = calculate_metrics(
            y_test,
            result['test_pred'],
            result.get('test_proba')
        )
        
        row = {
            'Model': model_name,
            'Accuracy': metrics['accuracy'],
            'Precision': metrics['precision'],
            'Recall': metrics['recall'],
            'F1 Score': metrics['f1_score'],
            'CV Mean': result['cv_mean'],
            'CV Std': result['cv_std']
        }
        
        if 'auc_roc' in metrics:
            row['AUC-ROC'] = metrics['auc_roc']
        
        comparison_data.append(row)
    
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df = comparison_df.sort_values('F1 Score', ascending=False)
    
    if save_path:
        comparison_df.to_csv(save_path, index=False)
        print(f"  Saved: {save_path}")
    
    return comparison_df


def plot_metrics_comparison(comparison_df: pd.DataFrame, save_path: str = None) -> None:
    """
    Plot bar chart comparing all models across metrics.
    
    Parameters:
    -----------
    comparison_df : pd.DataFrame
        DataFrame with model comparison metrics
    save_path : str, optional
        Path to save the figure
    """
    metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(comparison_df))
    width = 0.2
    
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6']
    
    for i, metric in enumerate(metrics_to_plot):
        if metric in comparison_df.columns:
            offset = width * (i - 1.5)
            bars = ax.bar(x + offset, comparison_df[metric], width, 
                         label=metric, color=colors[i], edgecolor='black')
    
    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(comparison_df['Model'], rotation=15, ha='right')
    ax.set_ylim(0, 1.1)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.show()


def plot_all_confusion_matrices(results: dict, y_test: np.ndarray,
                                 save_path: str = None) -> None:
    """
    Plot confusion matrices for all models in a grid.
    
    Parameters:
    -----------
    results : dict
        Dictionary containing training results
    y_test : np.ndarray
        True test labels
    save_path : str, optional
        Path to save the figure
    """
    n_models = len(results)
    n_cols = 3
    n_rows = (n_models + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
    axes = axes.flatten()
    
    for i, (model_name, result) in enumerate(results.items()):
        cm = confusion_matrix(y_test, result['test_pred'])
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                    xticklabels=['No Diabetes', 'Diabetes'],
                    yticklabels=['No Diabetes', 'Diabetes'],
                    cbar=False)
        
        axes[i].set_ylabel('Actual')
        axes[i].set_xlabel('Predicted')
        axes[i].set_title(f'{model_name}', fontsize=12, fontweight='bold')
    
    # Hide empty subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    
    plt.suptitle('Confusion Matrices: All Models', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.show()


def plot_all_roc_curves(results: dict, y_test: np.ndarray,
                         save_path: str = None) -> None:
    """
    Plot ROC curves for all models on the same graph.
    
    Parameters:
    -----------
    results : dict
        Dictionary containing training results
    y_test : np.ndarray
        True test labels
    save_path : str, optional
        Path to save the figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
    
    for (model_name, result), color in zip(results.items(), colors):
        if result.get('test_proba') is not None:
            fpr, tpr, _ = roc_curve(y_test, result['test_proba'])
            auc = roc_auc_score(y_test, result['test_proba'])
            ax.plot(fpr, tpr, color=color, lw=2, 
                    label=f'{model_name} (AUC = {auc:.3f})')
    
    ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--', 
            label='Random Classifier')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves: All Models', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.show()


def run_full_evaluation(results: dict, y_test: np.ndarray,
                         output_dir: str = 'plots') -> pd.DataFrame:
    """
    Run complete model evaluation.
    
    Parameters:
    -----------
    results : dict
        Dictionary containing training results
    y_test : np.ndarray
        True test labels
    output_dir : str
        Directory to save plots
        
    Returns:
    --------
    pd.DataFrame
        Model comparison table
    """
    print("\n" + "="*50)
    print("MODEL EVALUATION")
    print("="*50)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Generate comparison table
    print("\n1. Computing evaluation metrics...")
    comparison_df = compare_models_evaluation(
        results, y_test, 
        f'{output_dir}/metrics_comparison.csv'
    )
    print("\n" + comparison_df.round(4).to_string(index=False))
    
    # 2. Plot metrics comparison
    print("\n2. Plotting metrics comparison...")
    plot_metrics_comparison(comparison_df, f'{output_dir}/metrics_comparison.png')
    
    # 3. Plot all confusion matrices
    print("\n3. Plotting confusion matrices...")
    plot_all_confusion_matrices(results, y_test, f'{output_dir}/confusion_matrices.png')
    
    # 4. Plot all ROC curves
    print("\n4. Plotting ROC curves...")
    plot_all_roc_curves(results, y_test, f'{output_dir}/roc_curves.png')
    
    # 5. Print classification reports for best model
    best_model_name = comparison_df.iloc[0]['Model']
    print(f"\n5. Detailed report for best model ({best_model_name}):")
    print_classification_report(y_test, results[best_model_name]['test_pred'], best_model_name)
    
    print("\n" + "="*50)
    print("EVALUATION COMPLETE")
    print("="*50)
    
    return comparison_df


# Quick test when running this file directly
if __name__ == "__main__":
    from data_loader import load_diabetes_dataset
    from preprocessing import preprocess_pipeline
    from model_training import ModelTrainer
    
    df = load_diabetes_dataset()
    X_train, X_test, y_train, y_test, scaler = preprocess_pipeline(df)
    
    trainer = ModelTrainer()
    results = trainer.train_all_models(X_train, y_train, X_test, y_test)
    
    comparison_df = run_full_evaluation(results, y_test)

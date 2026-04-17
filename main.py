"""
Medical Diagnosis System - Main Script
--------------------------------------
This script orchestrates the entire ML pipeline:
1. Load data
2. Preprocess data
3. Perform EDA
4. Feature selection
5. Train models
6. Evaluate models
7. Save best model

Run this script to execute the complete pipeline:
    python main.py
"""

import os
import sys

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import load_diabetes_dataset, save_dataset
from preprocessing import preprocess_pipeline
from eda import run_full_eda
from feature_selection import run_feature_selection
from model_training import ModelTrainer, plot_cv_comparison
from evaluation import run_full_evaluation
import joblib


def main():
    """
    Main function to run the complete ML pipeline.
    """
    print("\n" + "="*60)
    print("   MEDICAL DIAGNOSIS SYSTEM - DIABETES PREDICTION")
    print("="*60)
    
    # Create output directories
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('plots', exist_ok=True)
    
    # =========================================================
    # STEP 1: LOAD DATA
    # =========================================================
    print("\n" + "="*60)
    print("STEP 1: LOADING DATA")
    print("="*60)
    
    # Try to load from local file, otherwise create dataset
    df = load_diabetes_dataset('data/diabetes.csv')
    
    # Save dataset for future use
    save_dataset(df, 'data/diabetes.csv')
    
    print(f"\nDataset Shape: {df.shape}")
    print(f"Features: {list(df.columns[:-1])}")
    print(f"Target: {df.columns[-1]}")
    
    # =========================================================
    # STEP 2: EXPLORATORY DATA ANALYSIS
    # =========================================================
    print("\n" + "="*60)
    print("STEP 2: EXPLORATORY DATA ANALYSIS")
    print("="*60)
    
    run_full_eda(df, output_dir='plots')
    
    # =========================================================
    # STEP 3: DATA PREPROCESSING
    # =========================================================
    print("\n" + "="*60)
    print("STEP 3: DATA PREPROCESSING")
    print("="*60)
    
    X_train, X_test, y_train, y_test, scaler = preprocess_pipeline(df)
    
    # Save the scaler for later use in the app
    joblib.dump(scaler, 'models/scaler.pkl')
    print("  Scaler saved to: models/scaler.pkl")
    
    # =========================================================
    # STEP 4: FEATURE SELECTION
    # =========================================================
    print("\n" + "="*60)
    print("STEP 4: FEATURE SELECTION")
    print("="*60)
    
    importance_df = run_feature_selection(X_train, y_train, output_dir='plots')
    
    # =========================================================
    # STEP 5: MODEL TRAINING
    # =========================================================
    print("\n" + "="*60)
    print("STEP 5: MODEL TRAINING")
    print("="*60)
    
    trainer = ModelTrainer()
    results = trainer.train_all_models(X_train, y_train, X_test, y_test)
    
    # Plot cross-validation comparison
    plot_cv_comparison(results, 'plots/cv_comparison.png')
    
    # =========================================================
    # STEP 6: MODEL EVALUATION
    # =========================================================
    print("\n" + "="*60)
    print("STEP 6: MODEL EVALUATION")
    print("="*60)
    
    comparison_df = run_full_evaluation(results, y_test, output_dir='plots')
    
    # =========================================================
    # STEP 7: SAVE BEST MODEL
    # =========================================================
    print("\n" + "="*60)
    print("STEP 7: SAVING BEST MODEL")
    print("="*60)
    
    best_name, best_model, best_score = trainer.get_best_model()
    trainer.save_model(best_model, 'models/best_model.pkl')
    
    # Save feature names for the app
    feature_names = list(X_train.columns)
    joblib.dump(feature_names, 'models/feature_names.pkl')
    print(f"  Feature names saved to: models/feature_names.pkl")
    
    # =========================================================
    # SUMMARY
    # =========================================================
    print("\n" + "="*60)
    print("PIPELINE COMPLETE - SUMMARY")
    print("="*60)
    
    print(f"\n  Dataset: Pima Indians Diabetes")
    print(f"  Samples: {len(df)}")
    print(f"  Features: {len(df.columns) - 1}")
    print(f"\n  Best Model: {best_name}")
    print(f"  CV Accuracy: {best_score:.4f}")
    
    print("\n  Files Generated:")
    print("  ├── data/diabetes.csv")
    print("  ├── models/best_model.pkl")
    print("  ├── models/scaler.pkl")
    print("  ├── models/feature_names.pkl")
    print("  └── plots/")
    print("      ├── target_distribution.png")
    print("      ├── feature_distributions.png")
    print("      ├── correlation_matrix.png")
    print("      ├── boxplots_by_outcome.png")
    print("      ├── pairplot.png")
    print("      ├── feature_importance.png")
    print("      ├── cv_comparison.png")
    print("      ├── metrics_comparison.png")
    print("      ├── metrics_comparison.csv")
    print("      ├── confusion_matrices.png")
    print("      └── roc_curves.png")
    
    print("\n  Next Step: Run the Streamlit app")
    print("    streamlit run app.py")
    
    print("\n" + "="*60)
    
    return comparison_df, best_model


if __name__ == "__main__":
    comparison_df, best_model = main()

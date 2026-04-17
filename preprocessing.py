"""
Data Preprocessing Module
-------------------------
This module handles all data cleaning and transformation tasks:
- Handling missing values
- Handling zero values that should be missing
- Feature scaling/normalization
- Train-test splitting
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
import warnings

warnings.filterwarnings('ignore')


def check_data_quality(df: pd.DataFrame) -> dict:
    """
    Analyze dataset for quality issues.
    
    In medical datasets, certain zero values are actually missing data.
    For example, a blood pressure of 0 is impossible for a living person.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataset
        
    Returns:
    --------
    dict
        Dictionary containing data quality metrics
    """
    quality_report = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'missing_values': df.isnull().sum().to_dict(),
        'zero_values': {},
        'duplicate_rows': df.duplicated().sum()
    }
    
    # Columns where 0 is biologically impossible (likely missing data)
    impossible_zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    
    for col in impossible_zero_cols:
        if col in df.columns:
            zero_count = (df[col] == 0).sum()
            quality_report['zero_values'][col] = zero_count
            
    return quality_report


def handle_missing_values(df: pd.DataFrame, strategy: str = 'median') -> pd.DataFrame:
    """
    Handle missing and invalid values in the dataset.
    
    Medical datasets often have:
    1. Actual NaN/null values
    2. Zero values that should be treated as missing
       (e.g., blood pressure can't be 0 for a living person)
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataset with potential missing values
    strategy : str
        Imputation strategy: 'median', 'mean', or 'mode'
        Median is preferred for medical data as it's robust to outliers
        
    Returns:
    --------
    pd.DataFrame
        Dataset with missing values handled
    """
    df_clean = df.copy()
    
    # Columns where 0 should be treated as missing (biologically impossible)
    zero_as_missing = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    
    # Replace 0 with NaN for these columns
    for col in zero_as_missing:
        if col in df_clean.columns:
            zero_count = (df_clean[col] == 0).sum()
            if zero_count > 0:
                print(f"  Replacing {zero_count} zero values in '{col}' with NaN")
                df_clean[col] = df_clean[col].replace(0, np.nan)
    
    # Now impute all missing values (original NaN + zeros we just converted)
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    
    # Don't impute the target column
    cols_to_impute = [col for col in numeric_cols if col != 'Outcome']
    
    if strategy == 'median':
        imputer = SimpleImputer(strategy='median')
    elif strategy == 'mean':
        imputer = SimpleImputer(strategy='mean')
    else:
        imputer = SimpleImputer(strategy='most_frequent')
    
    # Apply imputation
    df_clean[cols_to_impute] = imputer.fit_transform(df_clean[cols_to_impute])
    
    print(f"  Imputation complete using {strategy} strategy")
    
    return df_clean


def remove_outliers(df: pd.DataFrame, method: str = 'iqr', threshold: float = 1.5) -> pd.DataFrame:
    """
    Remove or cap outliers in the dataset.
    
    Outliers can significantly affect model performance.
    We use the IQR (Interquartile Range) method:
    - Calculate Q1 (25th percentile) and Q3 (75th percentile)
    - IQR = Q3 - Q1
    - Outliers are values below Q1 - 1.5*IQR or above Q3 + 1.5*IQR
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataset
    method : str
        'iqr' for IQR method, 'zscore' for Z-score method
    threshold : float
        Multiplier for IQR (default 1.5) or Z-score threshold (default 3)
        
    Returns:
    --------
    pd.DataFrame
        Dataset with outliers handled
    """
    df_clean = df.copy()
    
    # Don't process the target column
    numeric_cols = [col for col in df_clean.select_dtypes(include=[np.number]).columns 
                   if col != 'Outcome']
    
    outliers_removed = 0
    
    if method == 'iqr':
        for col in numeric_cols:
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            
            # Count outliers
            outliers = ((df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)).sum()
            outliers_removed += outliers
            
            # Cap outliers instead of removing (preserves sample size)
            df_clean[col] = df_clean[col].clip(lower=lower_bound, upper=upper_bound)
    
    print(f"  Capped {outliers_removed} outlier values using IQR method")
    
    return df_clean


def scale_features(X: pd.DataFrame, method: str = 'standard') -> tuple:
    """
    Scale/normalize features for better model performance.
    
    Why scaling matters:
    - Many ML algorithms (SVM, KNN, Neural Networks) are sensitive to feature scales
    - Features with larger ranges can dominate the learning process
    - Scaling ensures all features contribute equally
    
    Methods:
    - StandardScaler: Transforms to mean=0, std=1 (good for normally distributed data)
    - MinMaxScaler: Transforms to range [0, 1] (good for bounded data)
    
    Parameters:
    -----------
    X : pd.DataFrame
        Feature matrix to scale
    method : str
        'standard' for StandardScaler, 'minmax' for MinMaxScaler
        
    Returns:
    --------
    tuple
        (scaled_features, scaler_object)
    """
    if method == 'standard':
        scaler = StandardScaler()
    else:
        scaler = MinMaxScaler()
    
    # Fit and transform
    X_scaled = scaler.fit_transform(X)
    
    # Convert back to DataFrame for easier handling
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    
    print(f"  Features scaled using {method} scaler")
    
    return X_scaled, scaler


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, 
               random_state: int = 42) -> tuple:
    """
    Split data into training and testing sets.
    
    Why we split:
    - Training set: Used to train the model
    - Testing set: Used to evaluate model performance on unseen data
    - This helps detect overfitting (model memorizing instead of learning)
    
    Parameters:
    -----------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target variable
    test_size : float
        Proportion of data for testing (0.2 = 20%)
    random_state : int
        Seed for reproducibility
        
    Returns:
    --------
    tuple
        (X_train, X_test, y_train, y_test)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y  # Ensures same class distribution in train and test sets
    )
    
    print(f"  Data split: {len(X_train)} training samples, {len(X_test)} testing samples")
    print(f"  Training set class distribution: {y_train.value_counts().to_dict()}")
    print(f"  Testing set class distribution: {y_test.value_counts().to_dict()}")
    
    return X_train, X_test, y_train, y_test


def preprocess_pipeline(df: pd.DataFrame, scale: bool = True) -> tuple:
    """
    Complete preprocessing pipeline.
    
    Combines all preprocessing steps into one function:
    1. Check data quality
    2. Handle missing values
    3. Handle outliers
    4. Split into features and target
    5. Scale features (optional)
    6. Split into train and test sets
    
    Parameters:
    -----------
    df : pd.DataFrame
        Raw input dataset
    scale : bool
        Whether to scale features
        
    Returns:
    --------
    tuple
        (X_train, X_test, y_train, y_test, scaler)
    """
    print("\n" + "="*50)
    print("PREPROCESSING PIPELINE")
    print("="*50)
    
    # Step 1: Check data quality
    print("\n1. Checking data quality...")
    quality = check_data_quality(df)
    print(f"   Total samples: {quality['total_rows']}")
    print(f"   Duplicate rows: {quality['duplicate_rows']}")
    
    # Step 2: Handle missing values
    print("\n2. Handling missing values...")
    df_clean = handle_missing_values(df, strategy='median')
    
    # Step 3: Handle outliers
    print("\n3. Handling outliers...")
    df_clean = remove_outliers(df_clean, method='iqr')
    
    # Step 4: Split features and target
    print("\n4. Separating features and target...")
    X = df_clean.drop('Outcome', axis=1)
    y = df_clean['Outcome']
    print(f"   Features: {list(X.columns)}")
    print(f"   Target: Outcome (0 = No Diabetes, 1 = Diabetes)")
    
    # Step 5: Scale features
    scaler = None
    if scale:
        print("\n5. Scaling features...")
        X, scaler = scale_features(X, method='standard')
    
    # Step 6: Split data
    print("\n6. Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)
    
    print("\n" + "="*50)
    print("PREPROCESSING COMPLETE")
    print("="*50)
    
    return X_train, X_test, y_train, y_test, scaler


# Quick test when running this file directly
if __name__ == "__main__":
    from data_loader import load_diabetes_dataset
    
    df = load_diabetes_dataset()
    X_train, X_test, y_train, y_test, scaler = preprocess_pipeline(df)
    
    print("\n\nFinal shapes:")
    print(f"X_train: {X_train.shape}")
    print(f"X_test: {X_test.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"y_test: {y_test.shape}")

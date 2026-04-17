"""
Exploratory Data Analysis (EDA) Module
--------------------------------------
This module provides functions for visualizing and understanding the dataset.
EDA helps us:
- Understand data distributions
- Identify patterns and relationships
- Detect anomalies
- Guide feature engineering decisions
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set style for all plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def create_output_dir(output_dir: str = 'plots') -> str:
    """Create directory for saving plots."""
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def plot_target_distribution(df: pd.DataFrame, save_path: str = None) -> None:
    """
    Plot the distribution of the target variable.
    
    This shows class balance/imbalance:
    - Balanced: Roughly equal positive and negative cases
    - Imbalanced: One class significantly outnumbers the other
    
    Class imbalance can affect model performance and requires special handling.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset with 'Outcome' column
    save_path : str, optional
        Path to save the figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Count plot
    ax1 = axes[0]
    counts = df['Outcome'].value_counts()
    colors = ['#2ecc71', '#e74c3c']  # Green for no diabetes, red for diabetes
    bars = ax1.bar(['No Diabetes (0)', 'Diabetes (1)'], counts.values, color=colors, edgecolor='black')
    
    # Add count labels on bars
    for bar, count in zip(bars, counts.values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, 
                str(count), ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax1.set_xlabel('Diagnosis', fontsize=12)
    ax1.set_ylabel('Count', fontsize=12)
    ax1.set_title('Target Variable Distribution', fontsize=14, fontweight='bold')
    
    # Pie chart
    ax2 = axes[1]
    percentages = counts.values / counts.sum() * 100
    ax2.pie(counts.values, labels=[f'No Diabetes\n({percentages[0]:.1f}%)', 
                                    f'Diabetes\n({percentages[1]:.1f}%)'],
            colors=colors, autopct='', startangle=90, explode=(0, 0.05),
            shadow=True, textprops={'fontsize': 12})
    ax2.set_title('Class Distribution (%)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.show()


def plot_feature_distributions(df: pd.DataFrame, save_path: str = None) -> None:
    """
    Plot histograms showing the distribution of each feature.
    
    Understanding distributions helps us:
    - Identify skewed features that may need transformation
    - Spot unusual patterns or data quality issues
    - Choose appropriate preprocessing methods
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset with feature columns
    save_path : str, optional
        Path to save the figure
    """
    features = [col for col in df.columns if col != 'Outcome']
    n_features = len(features)
    
    # Calculate grid dimensions
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 4))
    axes = axes.flatten()
    
    for i, feature in enumerate(features):
        ax = axes[i]
        
        # Plot histogram with KDE (Kernel Density Estimation)
        ax.hist(df[feature], bins=30, color='steelblue', edgecolor='black', alpha=0.7)
        ax.axvline(df[feature].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df[feature].mean():.2f}')
        ax.axvline(df[feature].median(), color='green', linestyle='--', linewidth=2, label=f'Median: {df[feature].median():.2f}')
        
        ax.set_xlabel(feature, fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.set_title(f'Distribution of {feature}', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
    
    # Hide empty subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    
    plt.suptitle('Feature Distributions', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.show()


def plot_correlation_matrix(df: pd.DataFrame, save_path: str = None) -> None:
    """
    Plot correlation heatmap between all features.
    
    Correlation analysis helps us:
    - Identify features strongly related to the target
    - Find redundant features (highly correlated with each other)
    - Understand feature relationships
    
    Correlation values:
    - +1: Perfect positive correlation
    - -1: Perfect negative correlation
    - 0: No linear correlation
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset with numeric columns
    save_path : str, optional
        Path to save the figure
    """
    # Calculate correlation matrix
    corr_matrix = df.corr()
    
    # Create mask for upper triangle (avoid redundancy)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Create heatmap
    sns.heatmap(corr_matrix, 
                mask=mask,
                annot=True, 
                fmt='.2f',
                cmap='RdYlBu_r',  # Red for negative, Blue for positive
                center=0,
                square=True,
                linewidths=0.5,
                cbar_kws={'shrink': 0.8, 'label': 'Correlation'},
                annot_kws={'fontsize': 10})
    
    plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold', pad=20)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.show()
    
    # Print features most correlated with target
    if 'Outcome' in corr_matrix.columns:
        target_corr = corr_matrix['Outcome'].drop('Outcome').sort_values(key=abs, ascending=False)
        print("\n  Features most correlated with Diabetes (Outcome):")
        for feat, corr in target_corr.head(5).items():
            direction = "↑" if corr > 0 else "↓"
            print(f"    {feat}: {corr:.3f} {direction}")


def plot_boxplots_by_outcome(df: pd.DataFrame, save_path: str = None) -> None:
    """
    Plot boxplots comparing feature distributions between outcomes.
    
    Boxplots help us visualize:
    - Median value (line in the box)
    - Interquartile range (the box)
    - Outliers (dots outside whiskers)
    - Differences between diabetic and non-diabetic patients
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset with features and 'Outcome' column
    save_path : str, optional
        Path to save the figure
    """
    features = [col for col in df.columns if col != 'Outcome']
    n_features = len(features)
    
    n_cols = 2
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, n_rows * 3.5))
    axes = axes.flatten()
    
    colors = {'0': '#2ecc71', '1': '#e74c3c'}
    
    for i, feature in enumerate(features):
        ax = axes[i]
        
        # Create boxplot
        df.boxplot(column=feature, by='Outcome', ax=ax, 
                   patch_artist=True,
                   boxprops=dict(facecolor='lightblue'),
                   medianprops=dict(color='red', linewidth=2))
        
        ax.set_xlabel('Outcome (0=No Diabetes, 1=Diabetes)', fontsize=10)
        ax.set_ylabel(feature, fontsize=10)
        ax.set_title(f'{feature} by Outcome', fontsize=12, fontweight='bold')
    
    # Hide empty subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    
    plt.suptitle('Feature Distributions by Diabetes Outcome', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.show()


def plot_pairplot(df: pd.DataFrame, features: list = None, save_path: str = None) -> None:
    """
    Create pairwise scatter plots for selected features.
    
    Pairplots help identify:
    - Linear and non-linear relationships between features
    - Clusters or groupings in the data
    - Feature combinations that separate classes
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset with features and 'Outcome' column
    features : list, optional
        Subset of features to plot (default: top 4 by correlation with target)
    save_path : str, optional
        Path to save the figure
    """
    if features is None:
        # Select top 4 features by correlation with Outcome
        corr_with_target = df.corr()['Outcome'].drop('Outcome').abs().sort_values(ascending=False)
        features = corr_with_target.head(4).index.tolist()
    
    plot_df = df[features + ['Outcome']].copy()
    plot_df['Outcome'] = plot_df['Outcome'].map({0: 'No Diabetes', 1: 'Diabetes'})
    
    g = sns.pairplot(plot_df, hue='Outcome', 
                     palette={'No Diabetes': '#2ecc71', 'Diabetes': '#e74c3c'},
                     diag_kind='kde',
                     plot_kws={'alpha': 0.6, 's': 30},
                     corner=True)
    
    g.fig.suptitle('Pairwise Feature Relationships', fontsize=16, fontweight='bold', y=1.02)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.show()


def generate_statistical_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate comprehensive statistical summary of the dataset.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataset
        
    Returns:
    --------
    pd.DataFrame
        Statistical summary table
    """
    summary = df.describe().T
    summary['missing'] = df.isnull().sum()
    summary['zeros'] = (df == 0).sum()
    summary['skewness'] = df.skew()
    summary['kurtosis'] = df.kurtosis()
    
    return summary.round(3)


def run_full_eda(df: pd.DataFrame, output_dir: str = 'plots') -> None:
    """
    Run complete Exploratory Data Analysis.
    
    Generates all visualizations and saves them to the specified directory.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataset
    output_dir : str
        Directory to save plots
    """
    print("\n" + "="*50)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*50)
    
    create_output_dir(output_dir)
    
    # 1. Statistical Summary
    print("\n1. Statistical Summary:")
    summary = generate_statistical_summary(df)
    print(summary)
    
    # 2. Target Distribution
    print("\n2. Plotting target distribution...")
    plot_target_distribution(df, f'{output_dir}/target_distribution.png')
    
    # 3. Feature Distributions
    print("\n3. Plotting feature distributions...")
    plot_feature_distributions(df, f'{output_dir}/feature_distributions.png')
    
    # 4. Correlation Matrix
    print("\n4. Plotting correlation matrix...")
    plot_correlation_matrix(df, f'{output_dir}/correlation_matrix.png')
    
    # 5. Boxplots by Outcome
    print("\n5. Plotting boxplots by outcome...")
    plot_boxplots_by_outcome(df, f'{output_dir}/boxplots_by_outcome.png')
    
    # 6. Pairplot
    print("\n6. Plotting pairplot (top features)...")
    plot_pairplot(df, save_path=f'{output_dir}/pairplot.png')
    
    print("\n" + "="*50)
    print("EDA COMPLETE")
    print(f"All plots saved to '{output_dir}/' directory")
    print("="*50)


# Quick test when running this file directly
if __name__ == "__main__":
    from data_loader import load_diabetes_dataset
    
    df = load_diabetes_dataset()
    run_full_eda(df)

"""
Reusable EDA utility functions for the Titanic dataset analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def load_data(filepath: str) -> pd.DataFrame:
    """Load and return the Titanic dataset."""
    df = pd.read_csv(filepath)
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary of missing values per column."""
    missing = df.isnull().sum()
    percent = (missing / len(df)) * 100
    report = pd.DataFrame({"Missing Count": missing, "Missing %": percent})
    return report[report["Missing Count"] > 0].sort_values("Missing %", ascending=False)


def plot_survival_by_feature(df: pd.DataFrame, feature: str, save_path: str = None):
    """Plot survival rate grouped by a categorical feature."""
    fig, ax = plt.subplots(figsize=(8, 5))
    survival = df.groupby(feature)["Survived"].mean().reset_index()
    sns.barplot(data=survival, x=feature, y="Survived", palette="viridis", ax=ax)
    ax.set_title(f"Survival Rate by {feature}", fontsize=14, fontweight="bold")
    ax.set_ylabel("Survival Rate")
    ax.set_ylim(0, 1)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_age_distribution(df: pd.DataFrame, save_path: str = None):
    """Plot age distribution split by survival."""
    fig, ax = plt.subplots(figsize=(9, 5))
    df[df["Survived"] == 1]["Age"].dropna().plot(kind="hist", alpha=0.6, label="Survived", bins=30, ax=ax)
    df[df["Survived"] == 0]["Age"].dropna().plot(kind="hist", alpha=0.6, label="Did Not Survive", bins=30, ax=ax)
    ax.set_title("Age Distribution by Survival", fontsize=14, fontweight="bold")
    ax.set_xlabel("Age")
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def correlation_heatmap(df: pd.DataFrame, save_path: str = None):
    """Plot a heatmap of feature correlations."""
    numeric_df = df.select_dtypes(include=[np.number])
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()

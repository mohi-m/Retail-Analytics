"""
Modeling Module
===============
Functions for predictive modeling including CLV prediction, classification, and forecasting.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    GradientBoostingRegressor,
)
from sklearn.metrics import (
    mean_squared_error,
    r2_score,
    mean_absolute_error,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def prepare_train_test_split(X, y, test_size=0.2, random_state=42):
    """
    Prepare train-test split.

    Parameters:
    -----------
    X : pd.DataFrame or array-like
        Features
    y : pd.Series or array-like
        Target variable
    test_size : float
        Proportion of test set
    random_state : int
        Random state for reproducibility

    Returns:
    --------
    X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    logger.info(f"Train set size: {len(X_train)}, Test set size: {len(X_test)}")
    return X_train, X_test, y_train, y_test


def train_linear_regression(X_train, y_train, X_test, y_test):
    """
    Train linear regression model.

    Parameters:
    -----------
    X_train, y_train : Training data
    X_test, y_test : Test data

    Returns:
    --------
    model, metrics dict
    """
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    # Metrics
    metrics = {
        "train_r2": r2_score(y_train, y_pred_train),
        "test_r2": r2_score(y_test, y_pred_test),
        "train_rmse": np.sqrt(mean_squared_error(y_train, y_pred_train)),
        "test_rmse": np.sqrt(mean_squared_error(y_test, y_pred_test)),
        "train_mae": mean_absolute_error(y_train, y_pred_train),
        "test_mae": mean_absolute_error(y_test, y_pred_test),
    }

    logger.info("Linear Regression trained")
    logger.info(f"  Test R²: {metrics['test_r2']:.4f}")
    logger.info(f"  Test RMSE: {metrics['test_rmse']:.4f}")

    return model, metrics


def train_random_forest_regression(X_train, y_train, X_test, y_test, **kwargs):
    """
    Train random forest regression model.

    Parameters:
    -----------
    X_train, y_train : Training data
    X_test, y_test : Test data
    **kwargs : Additional parameters for RandomForestRegressor

    Returns:
    --------
    model, metrics dict
    """
    # Default parameters
    params = {
        "n_estimators": 100,
        "random_state": 42,
        "max_depth": 10,
        "min_samples_split": 5,
    }
    params.update(kwargs)

    model = RandomForestRegressor(**params)
    model.fit(X_train, y_train)

    # Predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    # Metrics
    metrics = {
        "train_r2": r2_score(y_train, y_pred_train),
        "test_r2": r2_score(y_test, y_pred_test),
        "train_rmse": np.sqrt(mean_squared_error(y_train, y_pred_train)),
        "test_rmse": np.sqrt(mean_squared_error(y_test, y_pred_test)),
        "train_mae": mean_absolute_error(y_train, y_pred_train),
        "test_mae": mean_absolute_error(y_test, y_pred_test),
    }

    logger.info("Random Forest Regression trained")
    logger.info(f"  Test R²: {metrics['test_r2']:.4f}")
    logger.info(f"  Test RMSE: {metrics['test_rmse']:.4f}")

    return model, metrics


def train_logistic_regression(X_train, y_train, X_test, y_test):
    """
    Train logistic regression classifier.

    Parameters:
    -----------
    X_train, y_train : Training data
    X_test, y_test : Test data

    Returns:
    --------
    model, metrics dict
    """
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train, y_train)

    # Predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Metrics
    metrics = {
        "train_accuracy": accuracy_score(y_train, y_pred_train),
        "test_accuracy": accuracy_score(y_test, y_pred_test),
        "precision": precision_score(
            y_test, y_pred_test, average="weighted", zero_division=0
        ),
        "recall": recall_score(
            y_test, y_pred_test, average="weighted", zero_division=0
        ),
        "f1": f1_score(y_test, y_pred_test, average="weighted", zero_division=0),
    }

    # ROC AUC if binary classification
    if len(np.unique(y_test)) == 2:
        metrics["roc_auc"] = roc_auc_score(y_test, y_pred_proba)

    logger.info("Logistic Regression trained")
    logger.info(f"  Test Accuracy: {metrics['test_accuracy']:.4f}")
    logger.info(f"  F1 Score: {metrics['f1']:.4f}")

    return model, metrics


def train_random_forest_classifier(X_train, y_train, X_test, y_test, **kwargs):
    """
    Train random forest classifier.

    Parameters:
    -----------
    X_train, y_train : Training data
    X_test, y_test : Test data
    **kwargs : Additional parameters for RandomForestClassifier

    Returns:
    --------
    model, metrics dict
    """
    # Default parameters
    params = {
        "n_estimators": 100,
        "random_state": 42,
        "max_depth": 10,
        "min_samples_split": 5,
    }
    params.update(kwargs)

    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)

    # Predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)

    # Metrics
    metrics = {
        "train_accuracy": accuracy_score(y_train, y_pred_train),
        "test_accuracy": accuracy_score(y_test, y_pred_test),
        "precision": precision_score(
            y_test, y_pred_test, average="weighted", zero_division=0
        ),
        "recall": recall_score(
            y_test, y_pred_test, average="weighted", zero_division=0
        ),
        "f1": f1_score(y_test, y_pred_test, average="weighted", zero_division=0),
    }

    # ROC AUC if binary classification
    if len(np.unique(y_test)) == 2:
        metrics["roc_auc"] = roc_auc_score(y_test, y_pred_proba[:, 1])

    logger.info("Random Forest Classifier trained")
    logger.info(f"  Test Accuracy: {metrics['test_accuracy']:.4f}")
    logger.info(f"  F1 Score: {metrics['f1']:.4f}")

    return model, metrics


def plot_regression_results(y_test, y_pred, title="Regression Results", save_path=None):
    """
    Plot regression predictions vs actual values.

    Parameters:
    -----------
    y_test : array-like
        Actual values
    y_pred : array-like
        Predicted values
    title : str
        Plot title
    save_path : str, optional
        Path to save the figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Scatter plot
    axes[0].scatter(y_test, y_pred, alpha=0.5, edgecolors="k", linewidth=0.5)
    axes[0].plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        "r--",
        lw=2,
        label="Perfect Prediction",
    )
    axes[0].set_xlabel("Actual Values", fontsize=12)
    axes[0].set_ylabel("Predicted Values", fontsize=12)
    axes[0].set_title(f"{title} - Actual vs Predicted", fontsize=14, fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Residuals
    residuals = y_test - y_pred
    axes[1].scatter(y_pred, residuals, alpha=0.5, edgecolors="k", linewidth=0.5)
    axes[1].axhline(y=0, color="r", linestyle="--", lw=2)
    axes[1].set_xlabel("Predicted Values", fontsize=12)
    axes[1].set_ylabel("Residuals", fontsize=12)
    axes[1].set_title(f"{title} - Residual Plot", fontsize=14, fontweight="bold")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"Regression plot saved to {save_path}")

    plt.show()


def plot_feature_importance(model, feature_names, top_n=15, save_path=None):
    """
    Plot feature importance for tree-based models.

    Parameters:
    -----------
    model : trained model
        Model with feature_importances_ attribute
    feature_names : list
        List of feature names
    top_n : int
        Number of top features to display
    save_path : str, optional
        Path to save the figure
    """
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    plt.figure(figsize=(12, 8))
    plt.barh(range(top_n), importances[indices], color="steelblue", edgecolor="black")
    plt.yticks(range(top_n), [feature_names[i] for i in indices])
    plt.xlabel("Feature Importance", fontsize=12)
    plt.title(f"Top {top_n} Feature Importances", fontsize=14, fontweight="bold")
    plt.gca().invert_yaxis()
    plt.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"Feature importance plot saved to {save_path}")

    plt.show()


def plot_confusion_matrix(y_test, y_pred, labels=None, save_path=None):
    """
    Plot confusion matrix for classification.

    Parameters:
    -----------
    y_test : array-like
        Actual labels
    y_pred : array-like
        Predicted labels
    labels : list, optional
        Class labels
    save_path : str, optional
        Path to save the figure
    """
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        square=True,
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"shrink": 0.8},
    )
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    plt.title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"Confusion matrix saved to {save_path}")

    plt.show()


def plot_roc_curve(y_test, y_pred_proba, save_path=None):
    """
    Plot ROC curve for binary classification.

    Parameters:
    -----------
    y_test : array-like
        Actual labels
    y_pred_proba : array-like
        Predicted probabilities
    save_path : str, optional
        Path to save the figure
    """
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    plt.figure(figsize=(10, 8))
    plt.plot(
        fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})"
    )
    plt.plot(
        [0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random Classifier"
    )
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title(
        "Receiver Operating Characteristic (ROC) Curve", fontsize=14, fontweight="bold"
    )
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"ROC curve saved to {save_path}")

    plt.show()


def compare_models(models_dict, X_test, y_test, task="regression"):
    """
    Compare multiple models.

    Parameters:
    -----------
    models_dict : dict
        Dictionary of {model_name: trained_model}
    X_test, y_test : Test data
    task : str
        'regression' or 'classification'

    Returns:
    --------
    pd.DataFrame
        Comparison results
    """
    results = []

    for name, model in models_dict.items():
        y_pred = model.predict(X_test)

        if task == "regression":
            r2 = r2_score(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mae = mean_absolute_error(y_test, y_pred)
            results.append({"Model": name, "R²": r2, "RMSE": rmse, "MAE": mae})
        else:  # classification
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
            rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
            f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
            results.append(
                {
                    "Model": name,
                    "Accuracy": acc,
                    "Precision": prec,
                    "Recall": rec,
                    "F1": f1,
                }
            )

    comparison_df = pd.DataFrame(results)
    logger.info("Model comparison completed")
    return comparison_df


if __name__ == "__main__":
    print("Modeling Module Loaded")
    print("Available functions:")
    print("  - train_linear_regression()")
    print("  - train_random_forest_regression()")
    print("  - train_logistic_regression()")
    print("  - train_random_forest_classifier()")
    print("  - plot_regression_results()")
    print("  - plot_feature_importance()")
    print("  - compare_models()")
